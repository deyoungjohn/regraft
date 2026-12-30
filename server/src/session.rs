//! Child session process: PR_SET_PDEATHSIG, pre-TLS arena reservation, HELLO/WELCOME,
//! and the ordered GPU command loop with ALIVE heartbeats and sticky fatal errors.

use crate::config::{load_tls_config, BusyConfig, ChildConfig, Secrets};
use crate::cuda::{CUresult, GpuContext, LoadedModule, SetupError, CUDA_ERROR_NOT_READY};
use crate::ptx::validate_ptx;
use crate::tls_io::{deadline_from_now, IoError, TlsConn};
use regraft_proto::{code, timeout, Domain, Message, MAX_DATA, SEQ_UNKNOWN, VERSION};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::os::fd::RawFd;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const SOCKET_FD: RawFd = 3;
pub const STATUS_PIPE_FD: RawFd = 4;
pub const STATUS_OK: u8 = b'O';
pub const STATUS_RETRY: u8 = b'R';
pub const MAX_ADDRESS_ATTEMPTS: u32 = 5;

const POLL_SLEEP: Duration = Duration::from_millis(1);
const IDLE_POLL_SLICE: Duration = Duration::from_millis(200);

/// Ensure this child dies immediately if its parent dies (PROTOCOL.md section 7).
fn bind_to_parent(expected_ppid: u32) {
    unsafe {
        libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
        if libc::getppid() as u32 != expected_ppid {
            std::process::exit(1);
        }
    }
}

fn write_status_and_close(byte: u8) {
    unsafe {
        let _ = libc::write(STATUS_PIPE_FD, &byte as *const u8 as *const libc::c_void, 1);
        libc::close(STATUS_PIPE_FD);
    }
}

fn format_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn send_regraft_error(conn: &mut TlsConn, failed_seq: u64, reply_seq: u64, chain: u32, err_code: u32, msg: String) {
    let err = Message::Error { failed_seq, domain: Domain::Regraft, fatal: true, code: err_code, message: msg };
    let _ = conn.send_frame(&err, reply_seq, chain, Some(deadline_from_now(timeout::HELLO)));
}

#[derive(Clone)]
struct FatalError {
    failed_seq: u64,
    domain: Domain,
    code: u32,
    message: String,
}

impl FatalError {
    fn to_message(&self) -> Message {
        Message::Error {
            failed_seq: self.failed_seq,
            domain: self.domain,
            fatal: true,
            code: self.code,
            message: self.message.clone(),
        }
    }
}

enum PreTlsResult {
    Ready(GpuContext),
    NoGpu(String),
    NoAddress(String),
    Busy,
}

pub fn run_child(cfg: ChildConfig) -> i32 {
    bind_to_parent(cfg.parent_pid);

    let tls = match load_tls_config(&cfg.cert, &cfg.key) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("regraft-server child: {e}");
            return 1;
        }
    };
    let secrets = match Secrets::load(&cfg.secrets) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("regraft-server child: {e}");
            return 1;
        }
    };

    // Reserve and clear the arena BEFORE the TLS handshake (PROTOCOL.md section 7).
    let pre = match GpuContext::setup_and_reserve() {
        Ok(gpu) => PreTlsResult::Ready(gpu),
        Err(SetupError::WrongAddress(detail)) => {
            if cfg.attempt < MAX_ADDRESS_ATTEMPTS {
                eprintln!(
                    "regraft-server: attempt {}/{} got wrong address ({detail}); retrying in new process",
                    cfg.attempt, MAX_ADDRESS_ATTEMPTS
                );
                write_status_and_close(STATUS_RETRY);
                return 0;
            }
            PreTlsResult::NoAddress(detail)
        }
        Err(SetupError::NoGpu(detail)) => PreTlsResult::NoGpu(detail),
    };

    write_status_and_close(STATUS_OK);
    handle_session(tls, secrets, pre, cfg.attempt)
}

pub fn run_busy_child(cfg: BusyConfig) -> i32 {
    bind_to_parent(cfg.parent_pid);

    let tls = match load_tls_config(&cfg.cert, &cfg.key) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("regraft-server busy child: {e}");
            return 1;
        }
    };
    let secrets = match Secrets::load(&cfg.secrets) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("regraft-server busy child: {e}");
            return 1;
        }
    };

    handle_session(tls, secrets, PreTlsResult::Busy, 0)
}

fn handle_session(tls: Arc<rustls::ServerConfig>, secrets: Secrets, pre: PreTlsResult, attempt: u32) -> i32 {
    let mut conn = match TlsConn::accept(SOCKET_FD, tls, deadline_from_now(timeout::HELLO)) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("regraft-server: TLS handshake failed: {e}");
            return 1;
        }
    };

    // Wait up to 10 s for a full HELLO frame (PROTOCOL.md section 6).
    let (hdr, msg) = match conn.read_frame(Some(deadline_from_now(timeout::HELLO))) {
        Ok(Some(pair)) => pair,
        Ok(None) => return 0,
        Err(IoError::Malformed(m)) => {
            send_regraft_error(&mut conn, SEQ_UNKNOWN, 0, 0, code::BAD_FRAME, m.to_string());
            return 1;
        }
        Err(IoError::Timeout) => {
            eprintln!("regraft-server: timed out waiting for HELLO");
            return 1;
        }
        Err(_) => return 1,
    };

    let chain = conn.chain_value();
    if hdr.seq != 0 {
        send_regraft_error(
            &mut conn,
            hdr.seq,
            hdr.seq,
            0,
            code::BAD_FRAME,
            format!("expected seq 0 for HELLO, got {}", hdr.seq),
        );
        return 1;
    }

    let (version, secret, wanted_base, wanted_len) = match msg {
        Message::Hello { version, secret, base, arena_len } => (version, secret, base, arena_len),
        _ => {
            send_regraft_error(&mut conn, hdr.seq, hdr.seq, 0, code::BAD_FRAME, "first message must be HELLO".into());
            return 1;
        }
    };

    if version != VERSION {
        send_regraft_error(
            &mut conn,
            0,
            0,
            chain,
            code::BAD_VERSION,
            format!("unsupported protocol version {version}; expected {VERSION}"),
        );
        return 1;
    }

    if !secrets.verify(&secret) {
        send_regraft_error(&mut conn, 0, 0, chain, code::BAD_SECRET, "authentication failed".into());
        return 1;
    }

    let gpu = match pre {
        PreTlsResult::Ready(g) => g,
        PreTlsResult::Busy => {
            send_regraft_error(&mut conn, 0, 0, chain, code::BUSY, "too many active sessions".into());
            return 0;
        }
        PreTlsResult::NoGpu(detail) => {
            send_regraft_error(&mut conn, 0, 0, chain, code::NO_GPU, detail);
            return 0;
        }
        PreTlsResult::NoAddress(detail) => {
            send_regraft_error(&mut conn, 0, 0, chain, code::NO_ADDRESS, detail);
            return 0;
        }
    };

    if wanted_base != gpu.arena_base || wanted_len != gpu.arena_len {
        send_regraft_error(
            &mut conn,
            0,
            0,
            chain,
            code::NO_ADDRESS,
            format!(
                "requested arena {wanted_base:#x} ({wanted_len} bytes) does not match reserved {:#x} ({} bytes)",
                gpu.arena_base, gpu.arena_len
            ),
        );
        return 0;
    }

    let mut session_id = [0u8; 16];
    if let Err(e) = getrandom::getrandom(&mut session_id) {
        send_regraft_error(&mut conn, 0, 0, chain, code::INTERNAL, format!("failed to generate session ID: {e}"));
        return 1;
    }

    let session_hex = format_hex(&session_id);
    let pid = std::process::id();
    // PROTOCOL.md section 7: print `session ID pid PID` to stdout.
    {
        let mut stdout = std::io::stdout().lock();
        let _ = writeln!(stdout, "session {session_hex} pid {pid}");
        let _ = stdout.flush();
    }
    eprintln!("regraft-server: session {session_hex} pid {pid} base {:#x} tries {attempt}", gpu.arena_base);

    let welcome = Message::Welcome {
        version: VERSION,
        cuda_version: gpu.cuda_version,
        base: gpu.arena_base,
        arena_len: gpu.arena_len,
        session: session_id,
        gpu: gpu.gpu_name.clone(),
        driver: gpu.driver_version.clone(),
    };
    if let Err(e) = conn.send_frame(&welcome, 0, chain, Some(deadline_from_now(timeout::HELLO))) {
        eprintln!("regraft-server: failed to send WELCOME: {e}");
        return 1;
    }

    run_command_loop(&gpu, &mut conn)
}

struct SessionState {
    next_seq: u64,
    last_completed_seq: u64,
    seen_module_ids: HashSet<u32>,
    modules: HashMap<u32, LoadedModule>,
    fatal: Option<FatalError>,
    /// Tracks unfinished asynchronous GPU work so ALIVE and the 60 s stuck-GPU timer stay active.
    pending_since: Option<Instant>,
    /// If exactly one async op was enqueued since the last idle check, remember its seq for attribution.
    pending_single_seq: Option<u64>,
    pending_count: u64,
}

impl SessionState {
    fn new() -> Self {
        Self {
            next_seq: 1,
            last_completed_seq: 0,
            seen_module_ids: HashSet::new(),
            modules: HashMap::new(),
            fatal: None,
            pending_since: None,
            pending_single_seq: None,
            pending_count: 0,
        }
    }

    fn note_gpu_enqueued(&mut self, seq: u64) {
        if self.pending_since.is_none() {
            self.pending_since = Some(Instant::now());
        }
        self.pending_count += 1;
        self.pending_single_seq = if self.pending_count == 1 { Some(seq) } else { None };
    }

    fn note_gpu_idle(&mut self) {
        self.pending_since = None;
        self.pending_single_seq = None;
        self.pending_count = 0;
    }

    fn async_failed_seq(&self) -> u64 {
        self.pending_single_seq.unwrap_or(SEQ_UNKNOWN)
    }

    fn set_fatal(&mut self, err: FatalError) {
        if self.fatal.is_none() {
            self.fatal = Some(err);
            self.note_gpu_idle();
        }
    }
}

enum PollAbort {
    StuckGpu,
    Io,
}

/// Poll `cuStreamQuery` until all queued GPU work completes, sending `ALIVE` every 1 s
/// and closing the connection if no work finishes within 60 s (PROTOCOL.md section 6).
fn wait_stream_idle(
    gpu: &GpuContext,
    conn: &mut TlsConn,
    state: &mut SessionState,
) -> Result<Result<(), CUresult>, PollAbort> {
    let wait_start = state.pending_since.unwrap_or_else(Instant::now);
    loop {
        match gpu.stream_query() {
            Ok(()) => {
                state.note_gpu_idle();
                return Ok(Ok(()));
            }
            Err(CUDA_ERROR_NOT_READY) => {
                if wait_start.elapsed() >= timeout::STUCK_GPU {
                    eprintln!("regraft-server: GPU work stuck for over 60 s; closing session");
                    return Err(PollAbort::StuckGpu);
                }
                if conn.last_sent().elapsed() >= timeout::ALIVE_EVERY {
                    if conn
                        .send_frame(
                            &Message::Alive,
                            state.last_completed_seq,
                            0,
                            Some(deadline_from_now(timeout::DEAD_SERVER)),
                        )
                        .is_err()
                    {
                        return Err(PollAbort::Io);
                    }
                }
                std::thread::sleep(POLL_SLEEP);
            }
            Err(rc) => {
                return Ok(Err(rc));
            }
        }
    }
}

fn maybe_send_alive(conn: &mut TlsConn, state: &SessionState) -> Result<(), ()> {
    if conn.last_sent().elapsed() >= timeout::ALIVE_EVERY {
        conn.send_frame(&Message::Alive, state.last_completed_seq, 0, Some(deadline_from_now(timeout::DEAD_SERVER)))
            .map_err(|_| ())?;
    }
    Ok(())
}

fn run_command_loop(gpu: &GpuContext, conn: &mut TlsConn) -> i32 {
    let mut state = SessionState::new();

    loop {
        // If GPU work is still running between requests, poll readability in short slices
        // so we keep sending ALIVE every 1 s and enforce the 60 s stuck-GPU timer.
        while state.fatal.is_none() && state.pending_since.is_some() {
            match conn.poll_readable(IDLE_POLL_SLICE) {
                Ok(true) => break,
                Ok(false) => match gpu.stream_query() {
                    Ok(()) => state.note_gpu_idle(),
                    Err(CUDA_ERROR_NOT_READY) => {
                        if state.pending_since.unwrap().elapsed() >= timeout::STUCK_GPU {
                            eprintln!("regraft-server: GPU work stuck for over 60 s; closing session");
                            return 1;
                        }
                        if maybe_send_alive(conn, &state).is_err() {
                            return 0;
                        }
                    }
                    Err(rc) => {
                        let failed_seq = state.async_failed_seq();
                        state.set_fatal(FatalError {
                            failed_seq,
                            domain: Domain::Cuda,
                            code: rc,
                            message: format!("CUDA stream error {rc}"),
                        });
                    }
                },
                Err(_) => return 0,
            }
        }

        // Check ALIVE timer between requests when work is still pending.
        if state.fatal.is_none() && state.pending_since.is_some() {
            if maybe_send_alive(conn, &state).is_err() {
                return 0;
            }
        }

        let (hdr, msg) = match conn.read_frame(None) {
            Ok(Some(pair)) => pair,
            Ok(None) => return 0,
            Err(IoError::Malformed(m)) => {
                send_regraft_error(conn, SEQ_UNKNOWN, 0, 0, code::BAD_FRAME, m.to_string());
                return 1;
            }
            Err(e) => {
                eprintln!("regraft-server: read_frame error: {e}");
                return 0;
            }
        };

        let req_seq = hdr.seq;
        let chain = conn.chain_value();

        if req_seq != state.next_seq {
            send_regraft_error(
                conn,
                req_seq,
                req_seq,
                0,
                code::BAD_FRAME,
                format!("expected seq {}, got {req_seq}", state.next_seq),
            );
            return 1;
        }
        state.next_seq += 1;

        // Reject server-only messages or duplicate HELLO.
        let has_reply = match &msg {
            Message::Load { .. } | Message::Get { .. } | Message::Checkpoint { .. } | Message::Sync => true,
            Message::Set { .. } | Message::Put { .. } | Message::Copy { .. } | Message::Run { .. } => false,
            _ => {
                send_regraft_error(
                    conn,
                    req_seq,
                    req_seq,
                    0,
                    code::BAD_FRAME,
                    format!("unexpected client message type {:#04x}", msg.kind()),
                );
                return 1;
            }
        };

        // PROTOCOL.md section 5: after the first fatal error, run nothing more in that session.
        // Ignore requests with no reply; answer all others with that same ERROR.
        if let Some(ref fatal) = state.fatal {
            if has_reply {
                let err_msg = fatal.to_message();
                if conn.send_frame(&err_msg, req_seq, chain, Some(deadline_from_now(timeout::DEAD_SERVER))).is_err() {
                    return 0;
                }
            }
            state.last_completed_seq = req_seq;
            continue;
        }

        match msg {
            Message::Load { module, ptx } => {
                if module == 0 || !state.seen_module_ids.insert(module) {
                    let err = FatalError {
                        failed_seq: req_seq,
                        domain: Domain::Regraft,
                        code: code::BAD_ARGUMENT,
                        message: format!("invalid or duplicate module ID {module}"),
                    };
                    let reply = err.to_message();
                    state.set_fatal(err);
                    if conn.send_frame(&reply, req_seq, chain, Some(deadline_from_now(timeout::DEAD_SERVER))).is_err() {
                        return 0;
                    }
                    state.last_completed_seq = req_seq;
                    continue;
                }

                if let Err(reason) = validate_ptx(&ptx) {
                    let reply = Message::Error {
                        failed_seq: req_seq,
                        domain: Domain::Regraft,
                        fatal: false,
                        code: code::UNSUPPORTED_PTX,
                        message: reason,
                    };
                    if conn.send_frame(&reply, req_seq, chain, Some(deadline_from_now(timeout::DEAD_SERVER))).is_err() {
                        return 0;
                    }
                    state.last_completed_seq = req_seq;
                    continue;
                }

                match gpu.load_module(&ptx) {
                    Ok((loaded_mod, kernels)) => {
                        state.modules.insert(module, loaded_mod);
                        let reply = Message::Loaded { module, kernels };
                        if conn
                            .send_frame(&reply, req_seq, chain, Some(deadline_from_now(timeout::DEAD_SERVER)))
                            .is_err()
                        {
                            return 0;
                        }
                    }
                    Err(rc) => {
                        // PROTOCOL.md section 5: CUDA error in LOAD is NOT fatal.
                        let reply = Message::Error {
                            failed_seq: req_seq,
                            domain: Domain::Cuda,
                            fatal: false,
                            code: rc,
                            message: format!("cuModuleLoadData failed with CUDA error {rc}"),
                        };
                        if conn
                            .send_frame(&reply, req_seq, chain, Some(deadline_from_now(timeout::DEAD_SERVER)))
                            .is_err()
                        {
                            return 0;
                        }
                    }
                }
                state.last_completed_seq = req_seq;
            }

            Message::Set { addr, count, value, width } => {
                let byte_len = match count.checked_mul(width as u64) {
                    Some(n) => n,
                    None => {
                        state.set_fatal(FatalError {
                            failed_seq: req_seq,
                            domain: Domain::Regraft,
                            code: code::BAD_ARGUMENT,
                            message: "SET byte length overflows u64".into(),
                        });
                        continue;
                    }
                };
                if let Err(reason) = gpu.check_range(addr, byte_len) {
                    state.set_fatal(FatalError {
                        failed_seq: req_seq,
                        domain: Domain::Regraft,
                        code: code::BAD_ARGUMENT,
                        message: format!("SET {reason}"),
                    });
                    continue;
                }
                match gpu.memset(addr, count, value, width) {
                    Ok(()) => {
                        state.note_gpu_enqueued(req_seq);
                        state.last_completed_seq = req_seq;
                    }
                    Err(rc) => {
                        state.set_fatal(FatalError {
                            failed_seq: req_seq,
                            domain: Domain::Cuda,
                            code: rc,
                            message: format!("SET failed with CUDA error {rc}"),
                        });
                    }
                }
            }

            Message::Put { addr, data } => {
                if let Err(reason) = gpu.check_range(addr, data.len() as u64) {
                    state.set_fatal(FatalError {
                        failed_seq: req_seq,
                        domain: Domain::Regraft,
                        code: code::BAD_ARGUMENT,
                        message: format!("PUT {reason}"),
                    });
                    continue;
                }
                match gpu.put(addr, &data) {
                    Ok(()) => {
                        state.note_gpu_enqueued(req_seq);
                        state.last_completed_seq = req_seq;
                    }
                    Err(rc) => {
                        state.set_fatal(FatalError {
                            failed_seq: req_seq,
                            domain: Domain::Cuda,
                            code: rc,
                            message: format!("PUT failed with CUDA error {rc}"),
                        });
                    }
                }
            }

            Message::Copy { dst, src, len } => {
                if let Err(reason) = gpu.check_range(dst, len).and_then(|()| gpu.check_range(src, len)) {
                    state.set_fatal(FatalError {
                        failed_seq: req_seq,
                        domain: Domain::Regraft,
                        code: code::BAD_ARGUMENT,
                        message: format!("COPY {reason}"),
                    });
                    continue;
                }
                let dst_end = dst + len;
                let src_end = src + len;
                if dst < src_end && src < dst_end {
                    state.set_fatal(FatalError {
                        failed_seq: req_seq,
                        domain: Domain::Regraft,
                        code: code::BAD_ARGUMENT,
                        message: "COPY ranges overlap".into(),
                    });
                    continue;
                }
                match gpu.copy(dst, src, len) {
                    Ok(()) => {
                        state.note_gpu_enqueued(req_seq);
                        state.last_completed_seq = req_seq;
                    }
                    Err(rc) => {
                        state.set_fatal(FatalError {
                            failed_seq: req_seq,
                            domain: Domain::Cuda,
                            code: rc,
                            message: format!("COPY failed with CUDA error {rc}"),
                        });
                    }
                }
            }

            Message::Run { module, kernel, grid, block, shared_bytes, args } => {
                if grid.contains(&0) || block.contains(&0) {
                    state.set_fatal(FatalError {
                        failed_seq: req_seq,
                        domain: Domain::Regraft,
                        code: code::BAD_ARGUMENT,
                        message: "RUN grid or block dimension is zero".into(),
                    });
                    continue;
                }
                let Some(loaded_mod) = state.modules.get(&module) else {
                    state.set_fatal(FatalError {
                        failed_seq: req_seq,
                        domain: Domain::Regraft,
                        code: code::BAD_ARGUMENT,
                        message: format!("RUN unknown module ID {module}"),
                    });
                    continue;
                };
                let Some(loaded_kernel) = loaded_mod.kernels.get(kernel as usize) else {
                    state.set_fatal(FatalError {
                        failed_seq: req_seq,
                        domain: Domain::Regraft,
                        code: code::BAD_ARGUMENT,
                        message: format!("RUN unknown kernel index {kernel} in module {module}"),
                    });
                    continue;
                };
                if args.len() != loaded_kernel.args_len as usize {
                    state.set_fatal(FatalError {
                        failed_seq: req_seq,
                        domain: Domain::Regraft,
                        code: code::BAD_ARGUMENT,
                        message: format!(
                            "RUN argument length {} does not match kernel expected {}",
                            args.len(),
                            loaded_kernel.args_len
                        ),
                    });
                    continue;
                }
                match gpu.launch(loaded_kernel, grid, block, shared_bytes, &args) {
                    Ok(()) => {
                        state.note_gpu_enqueued(req_seq);
                        state.last_completed_seq = req_seq;
                    }
                    Err(rc) => {
                        state.set_fatal(FatalError {
                            failed_seq: req_seq,
                            domain: Domain::Cuda,
                            code: rc,
                            message: format!("cuLaunchKernel failed with CUDA error {rc}"),
                        });
                    }
                }
            }

            Message::Get { addr, len, digest } => {
                if let Err(reason) = gpu.check_range(addr, len) {
                    let err = FatalError {
                        failed_seq: req_seq,
                        domain: Domain::Regraft,
                        code: code::BAD_ARGUMENT,
                        message: format!("GET {reason}"),
                    };
                    let reply = err.to_message();
                    state.set_fatal(err);
                    if conn.send_frame(&reply, req_seq, chain, Some(deadline_from_now(timeout::DEAD_SERVER))).is_err() {
                        return 0;
                    }
                    state.last_completed_seq = req_seq;
                    continue;
                }

                if !stream_read_and_reply(gpu, conn, &mut state, req_seq, chain, addr, len, digest) {
                    return 0;
                }
                state.last_completed_seq = req_seq;
            }

            Message::Checkpoint { used_len } => {
                if used_len > gpu.arena_len {
                    let err = FatalError {
                        failed_seq: req_seq,
                        domain: Domain::Regraft,
                        code: code::BAD_ARGUMENT,
                        message: format!("CHECKPOINT used_len {used_len} exceeds arena length {}", gpu.arena_len),
                    };
                    let reply = err.to_message();
                    state.set_fatal(err);
                    if conn.send_frame(&reply, req_seq, chain, Some(deadline_from_now(timeout::DEAD_SERVER))).is_err() {
                        return 0;
                    }
                    state.last_completed_seq = req_seq;
                    continue;
                }

                if !stream_read_and_reply(gpu, conn, &mut state, req_seq, chain, gpu.arena_base, used_len, false) {
                    return 0;
                }
                state.last_completed_seq = req_seq;
            }

            Message::Sync => {
                match wait_stream_idle(gpu, conn, &mut state) {
                    Ok(Ok(())) => {
                        if conn
                            .send_frame(&Message::Synced, req_seq, chain, Some(deadline_from_now(timeout::DEAD_SERVER)))
                            .is_err()
                        {
                            return 0;
                        }
                    }
                    Ok(Err(rc)) => {
                        let failed_seq = state.async_failed_seq();
                        let err = FatalError {
                            failed_seq,
                            domain: Domain::Cuda,
                            code: rc,
                            message: format!("CUDA error {rc} while synchronizing stream"),
                        };
                        let reply = err.to_message();
                        state.set_fatal(err);
                        if conn
                            .send_frame(&reply, req_seq, chain, Some(deadline_from_now(timeout::DEAD_SERVER)))
                            .is_err()
                        {
                            return 0;
                        }
                    }
                    Err(PollAbort::StuckGpu | PollAbort::Io) => return 0,
                }
                state.last_completed_seq = req_seq;
            }

            _ => unreachable!("non-client messages already rejected"),
        }
    }
}

/// Wait for all earlier GPU work, then read `[addr, addr + len)` in 1 MiB chunks,
/// hash with SHA-256, send `DATA` frames (unless `digest_only` or `len == 0`), and send `DONE`.
/// Returns `false` if the connection should close immediately.
fn stream_read_and_reply(
    gpu: &GpuContext,
    conn: &mut TlsConn,
    state: &mut SessionState,
    req_seq: u64,
    chain: u32,
    addr: u64,
    len: u64,
    digest_only: bool,
) -> bool {
    match wait_stream_idle(gpu, conn, state) {
        Ok(Ok(())) => {}
        Ok(Err(rc)) => {
            let failed_seq = state.async_failed_seq();
            let err = FatalError {
                failed_seq,
                domain: Domain::Cuda,
                code: rc,
                message: format!("CUDA error {rc} before read"),
            };
            let reply = err.to_message();
            state.set_fatal(err);
            return conn.send_frame(&reply, req_seq, chain, Some(deadline_from_now(timeout::DEAD_SERVER))).is_ok();
        }
        Err(PollAbort::StuckGpu | PollAbort::Io) => return false,
    }

    let mut hasher = Sha256::new();
    let mut offset: u64 = 0;

    while offset < len {
        let chunk_len = ((len - offset) as usize).min(MAX_DATA);
        let mut buf = vec![0u8; chunk_len];
        if let Err(rc) = gpu.dtoh(&mut buf, addr + offset) {
            let err = FatalError {
                failed_seq: req_seq,
                domain: Domain::Cuda,
                code: rc,
                message: format!("cuMemcpyDtoH_v2 failed with CUDA error {rc}"),
            };
            let reply = err.to_message();
            state.set_fatal(err);
            return conn.send_frame(&reply, req_seq, chain, Some(deadline_from_now(timeout::DEAD_SERVER))).is_ok();
        }
        hasher.update(&buf);

        if !digest_only {
            let data_msg = Message::Data { offset, data: buf };
            if conn.send_frame(&data_msg, req_seq, chain, Some(deadline_from_now(timeout::DEAD_SERVER))).is_err() {
                return false;
            }
        } else if maybe_send_alive(conn, state).is_err() {
            return false;
        }

        offset += chunk_len as u64;
    }

    let digest: [u8; 32] = hasher.finalize().into();
    let done = Message::Done { len, sha256: digest };
    conn.send_frame(&done, req_seq, chain, Some(deadline_from_now(timeout::DEAD_SERVER))).is_ok()
}
