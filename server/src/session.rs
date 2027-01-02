//! Child process of one connection: PR_SET_PDEATHSIG, TLS and HELLO, a session slot, then a forked process that sets
//! up the GPU, sends WELCOME and runs the ordered GPU command loop with per-op event progress, pinned uploads,
//! ALIVE heartbeats, and sticky fatal errors.

use crate::config::{load_tls_config, ChildConfig, Secrets};
use crate::cuda::{CUevent, CUresult, GpuContext, LoadedModule, PinnedBuf, SetupError, CUDA_ERROR_NOT_READY};
use crate::log::say;
use crate::ptx::validate_ptx;
use crate::tls_io::{deadline_from_now, FrameStep, IoError, TlsConn};
use regraft_proto::{code, timeout, Domain, Message, MAX_DATA, SEQ_UNKNOWN, VERSION};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::os::fd::{FromRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::time::{Duration, Instant};
use zeroize::Zeroize;

pub const SOCKET_FD: RawFd = 3;
/// A socket pair to the parent. The child asks for a session slot, and the parent answers.
pub const CONTROL_FD: RawFd = 4;
pub const ASK_SLOT: u8 = b'A';
pub const SLOT_YOURS: u8 = b'Y';
pub const SLOT_BUSY: u8 = b'B';
/// Instead of `ASK_SLOT`, with the reason as text after it. The parent decides whether to print it.
pub const FAILED: u8 = b'F';

const MAX_ADDRESS_ATTEMPTS: u32 = 5;

const POLL_SLEEP: Duration = Duration::from_millis(1);
const FRAME_POLL_SLICE: Duration = Duration::from_millis(200);
/// Cap in-flight pinned staging buffers at 16 MiB (16 x 1 MiB) per session.
const MAX_PINNED_BUFFERS: usize = 16;
/// Reclaim completed CUDA events periodically even when no read or sync arrives.
const REAP_EVERY_OPS: u64 = 256;
const MAX_POOLED_EVENTS: usize = 1024;
/// GPU operations that may be queued at once. Then the server reads no more until some finish.
const MAX_PENDING_OPS: usize = 4096;
/// Modules in one session, and their PTX in total. The server never unloads one, because a queued kernel may need it.
const MAX_MODULES: usize = 4096;
const MAX_MODULES_PTX: usize = 256 << 20;
const CUDA_ERROR_OUT_OF_MEMORY: CUresult = 2;

/// Ensure this child dies immediately if its parent dies (PROTOCOL.md section 7).
fn bind_to_parent(expected_ppid: u32) {
    unsafe {
        libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
        if libc::getppid() as u32 != expected_ppid {
            std::process::exit(1);
        }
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

/// For a client that has not shown a secret. Returns the exit code.
fn failed(mut control: UnixStream, why: &str) -> i32 {
    let _ = control.write_all(&[FAILED]).and_then(|()| control.write_all(why.as_bytes()));
    1
}

/// A client that knows a secret. Holds no secret itself.
struct Client {
    conn: TlsConn,
    control: UnixStream,
    wanted: (u64, u64),
}

pub fn run_child(cfg: ChildConfig) -> i32 {
    let checked = check_client(cfg);
    // The process that runs clients' GPU code starts as a copy of this one, and has no use for any secret.
    wipe_unused_stack();
    let Client { mut conn, mut control, wanted } = match checked {
        Ok(client) => client,
        Err(code) => return code,
    };

    // Only a client that knows a secret takes a session slot and GPU memory.
    let mut slot = [0u8];
    if control.write_all(&[ASK_SLOT]).and_then(|()| control.read_exact(&mut slot)).is_err() {
        return 1;
    }
    drop(control);
    if slot[0] != SLOT_YOURS {
        let chain = conn.chain_value();
        send_regraft_error(&mut conn, 0, 0, chain, code::BUSY, "too many active sessions".into());
        return 0;
    }
    for attempt in 1..=MAX_ADDRESS_ATTEMPTS {
        match fork_session(conn, wanted, attempt) {
            Forked::Retry(unused) => conn = unused,
            Forked::Ended(code) => return code,
        }
    }
    1
}

/// Overwrite what the functions called before this one left on the stack.
#[inline(never)]
fn wipe_unused_stack() {
    // Much more than `check_client` uses. Its largest part is the 16 KiB buffer in `TlsConn::drain_plaintext`.
    [0u8; 256 << 10].zeroize();
}

/// Do the TLS handshake and check `HELLO`. The error is the exit code. It is a function of its own, so that every
/// copy of a secret that the compiler makes here is in the part of the stack that `wipe_unused_stack` overwrites.
#[inline(never)]
fn check_client(cfg: ChildConfig) -> Result<Client, i32> {
    bind_to_parent(cfg.parent_pid);
    // SAFETY: the parent put this descriptor here for us, and nothing else uses it.
    let control = unsafe { UnixStream::from_raw_fd(CONTROL_FD) };

    let tls = match load_tls_config(&cfg.cert, &cfg.key) {
        Ok(c) => c,
        Err(e) => {
            return Err(failed(control, &e));
        }
    };
    let secrets = match Secrets::load(&cfg.secrets) {
        Ok(s) => s,
        Err(e) => {
            return Err(failed(control, &e));
        }
    };

    // 10 s total for TLS handshake + full HELLO frame (PROTOCOL.md section 6).
    let hello_deadline = deadline_from_now(timeout::HELLO);
    let mut conn = match TlsConn::accept(SOCKET_FD, tls, hello_deadline) {
        Ok(c) => c,
        Err(e) => {
            return Err(failed(control, &format!("TLS handshake failed: {e}")));
        }
    };

    let (hdr, msg) = match conn.read_frame(Some(hello_deadline)) {
        Ok(Some(pair)) => pair,
        Ok(None) => return Err(0),
        Err(IoError::Malformed(m)) => {
            send_regraft_error(&mut conn, SEQ_UNKNOWN, 0, 0, code::BAD_FRAME, m.to_string());
            return Err(1);
        }
        Err(IoError::Timeout) => {
            return Err(failed(control, "timed out waiting for HELLO"));
        }
        Err(_) => return Err(1),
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
        return Err(1);
    }

    let (version, mut secret, wanted_base, wanted_len) = match msg {
        Message::Hello { version, secret, base, arena_len } => (version, secret, base, arena_len),
        _ => {
            send_regraft_error(&mut conn, hdr.seq, hdr.seq, 0, code::BAD_FRAME, "first message must be HELLO".into());
            return Err(1);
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
        return Err(1);
    }

    let known = secrets.verify(&secret);
    secret.zeroize();
    conn.wipe_received();
    drop(secrets);
    if !known {
        send_regraft_error(&mut conn, 0, 0, chain, code::BAD_SECRET, "authentication failed".into());
        return Err(1);
    }
    conn.allow_long_frames();
    Ok(Client { conn, control, wanted: (wanted_base, wanted_len) })
}

enum Forked {
    /// The new process got another GPU address. It sent and read nothing, so the connection is as it was.
    Retry(TlsConn),
    Ended(i32),
}

/// Set up the GPU and serve the session in a new process, and wait until it ends. It inherits the connection, with
/// everything already received. A GPU address that was missed cannot be tried again in the same process.
fn fork_session(conn: TlsConn, wanted: (u64, u64), attempt: u32) -> Forked {
    let (mut ready, tell) = match std::io::pipe() {
        Ok(ends) => ends,
        Err(e) => {
            say(&format!("regraft-server: cannot make a pipe: {e}"));
            return Forked::Ended(1);
        }
    };
    let this = std::process::id();
    // SAFETY: this process has one thread and has not loaded CUDA, so the copy can go on as if nothing happened.
    let pid = unsafe { libc::fork() };
    if pid < 0 {
        say(&format!("regraft-server: cannot fork: {}", std::io::Error::last_os_error()));
        return Forked::Ended(1);
    }
    if pid == 0 {
        drop(ready);
        bind_to_parent(this);
        if attempt > 1 {
            move_later_mappings();
        }
        let gpu = GpuContext::setup_and_reserve();
        if let Err(SetupError::WrongAddress(detail)) = &gpu {
            if attempt < MAX_ADDRESS_ATTEMPTS {
                say(&format!(
                    "regraft-server: attempt {attempt}/{MAX_ADDRESS_ATTEMPTS} got wrong address ({detail}); retrying in new process"
                ));
                std::process::exit(1);
            }
        }
        // From here on, only this process uses the connection.
        let _ = (&tell).write_all(b"R");
        drop(tell);
        std::process::exit(start_session(conn, gpu, wanted, attempt));
    }
    drop(tell);
    let taken = matches!(ready.read(&mut [0u8]), Ok(1));
    if taken {
        // Closed without a word. Otherwise the client would not notice at once when the session's process dies.
        drop(conn);
        return Forked::Ended(wait_for(pid));
    }
    match wait_for(pid) {
        1 if attempt < MAX_ADDRESS_ATTEMPTS => Forked::Retry(conn),
        // Killed, or crashed in the driver.
        code => Forked::Ended(code),
    }
}

/// Returns the exit code, or 128 plus the signal.
fn wait_for(pid: libc::pid_t) -> i32 {
    let mut status = 0;
    // SAFETY: `status` is a valid place for the result.
    while unsafe { libc::waitpid(pid, &mut status, 0) } < 0 {
        if std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
            return 1;
        }
    }
    if libc::WIFEXITED(status) {
        libc::WEXITSTATUS(status)
    } else {
        128 + libc::WTERMSIG(status)
    }
}

/// A forked process has the memory layout of the one before it, and would miss the GPU address in the same way. An
/// unused mapping of random size, up to 1 TiB, moves what comes after it, as the kernel does for a new program.
fn move_later_mappings() {
    let mut random = [0u8; 8];
    if getrandom::getrandom(&mut random).is_ok() {
        let len = (u64::from_ne_bytes(random) % (1 << 28) + 1) << 12;
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
        // SAFETY: a new mapping that nothing reads or writes. If it fails, the layout stays as it is.
        unsafe { libc::mmap(std::ptr::null_mut(), len as usize, libc::PROT_NONE, flags, -1, 0) };
    }
}

/// Answer `HELLO`, then serve the session.
fn start_session(
    mut conn: TlsConn,
    gpu: Result<GpuContext, SetupError>,
    (wanted_base, wanted_len): (u64, u64),
    attempt: u32,
) -> i32 {
    let chain = conn.chain_value();

    let gpu = match gpu {
        Ok(g) => g,
        Err(e) => {
            let (code, detail) = match e {
                SetupError::NoGpu(detail) => (code::NO_GPU, detail),
                SetupError::WrongAddress(detail) => (code::NO_ADDRESS, detail),
            };
            send_regraft_error(&mut conn, 0, 0, chain, code, detail);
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
    say(&format!("regraft-server: session {session_hex} pid {pid} base {:#x} tries {attempt}", gpu.arena_base));

    if gpu.reaches_host_memory {
        say("regraft-server: warning: this driver lets GPU code read and write the server's own memory, with its TLS key. \
             Load nvidia-uvm with uvm_disable_hmm=1 to prevent that");
    }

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
        say(&format!("regraft-server: failed to send WELCOME: {e}"));
        return 1;
    }

    run_command_loop(&gpu, &mut conn)
}

struct PendingOp {
    seq: u64,
    event: CUevent,
    pinned_buf: Option<PinnedBuf>,
}

struct SessionState {
    next_seq: u64,
    last_completed_seq: u64,
    /// The last module ID that arrived, even if its load failed. IDs count up, so no later one may be as low.
    last_module_id: u32,
    modules: HashMap<u32, LoadedModule>,
    modules_ptx: usize,
    fatal: Option<FatalError>,
    /// In-order queue of GPU ops with a recorded `CUevent` each, so we reset the 60 s
    /// stuck-GPU timer whenever any single op finishes and recycle pinned upload buffers.
    pending_ops: VecDeque<PendingOp>,
    event_pool: Vec<CUevent>,
    pinned_pool: Vec<PinnedBuf>,
    pinned_total: usize,
    /// When the current busy period started or the last op finished. `None` when idle.
    last_progress: Option<Instant>,
    ops_since_reap: u64,
}

impl SessionState {
    fn new() -> Self {
        Self {
            next_seq: 1,
            last_completed_seq: 0,
            last_module_id: 0,
            modules: HashMap::new(),
            modules_ptx: 0,
            fatal: None,
            pending_ops: VecDeque::new(),
            event_pool: Vec::new(),
            pinned_pool: Vec::new(),
            pinned_total: 0,
            last_progress: None,
            ops_since_reap: 0,
        }
    }

    fn has_pending_work(&self) -> bool {
        !self.pending_ops.is_empty()
    }

    fn record_op(&mut self, gpu: &GpuContext, seq: u64, pinned_buf: Option<PinnedBuf>) -> Result<(), CUresult> {
        let ev = match self.event_pool.pop() {
            Some(ev) => ev,
            None => gpu.create_event()?,
        };
        if let Err(rc) = gpu.record_event(ev) {
            gpu.destroy_event(ev);
            if let Some(buf) = pinned_buf {
                self.pinned_pool.push(buf);
            }
            return Err(rc);
        }
        if self.pending_ops.is_empty() {
            self.last_progress = Some(Instant::now());
        }
        self.pending_ops.push_back(PendingOp { seq, event: ev, pinned_buf });
        Ok(())
    }

    /// Reclaim completed events (restarting `last_progress` each time an op finishes)
    /// and recycle any attached pinned host buffers.
    /// Returns `Ok(true)` if the stream is completely idle, `Ok(false)` if work is still running,
    /// or `Err((failed_seq, rc))` on a CUDA error.
    fn poll_progress(&mut self, gpu: &GpuContext) -> Result<bool, (u64, CUresult)> {
        while let Some(front) = self.pending_ops.front() {
            match gpu.event_query(front.event) {
                Ok(()) => {
                    let done = self.pending_ops.pop_front().unwrap();
                    if self.event_pool.len() < MAX_POOLED_EVENTS {
                        self.event_pool.push(done.event);
                    } else {
                        gpu.destroy_event(done.event);
                    }
                    if let Some(buf) = done.pinned_buf {
                        self.pinned_pool.push(buf);
                    }
                    self.last_progress = Some(Instant::now());
                }
                Err(CUDA_ERROR_NOT_READY) => {
                    return Ok(false);
                }
                Err(rc) => {
                    // Only blame `front.seq` when it is the sole unfinished request;
                    // otherwise an error from a later queued op can surface here.
                    let failed_seq = if self.pending_ops.len() == 1 { front.seq } else { SEQ_UNKNOWN };
                    return Err((failed_seq, rc));
                }
            }
        }
        match gpu.stream_query() {
            Ok(()) => {
                self.last_progress = None;
                Ok(true)
            }
            Err(CUDA_ERROR_NOT_READY) => Ok(false),
            Err(rc) => Err((SEQ_UNKNOWN, rc)),
        }
    }

    /// Periodically collect finished events without waiting for the GPU, so long streams
    /// of kernels without reads never accumulate unbounded CUDA events.
    fn maybe_reap(&mut self, gpu: &GpuContext) {
        self.ops_since_reap += 1;
        if self.ops_since_reap < REAP_EVERY_OPS {
            return;
        }
        self.ops_since_reap = 0;
        if let Err((failed_seq, rc)) = self.poll_progress(gpu) {
            self.set_fatal(FatalError {
                failed_seq,
                domain: Domain::Cuda,
                code: rc,
                message: format!("CUDA stream error {rc}"),
            });
        }
    }

    /// Choose `failed_seq` when a CUDA call for `req_seq` returns an error immediately.
    /// If earlier requests are still unfinished and `cuStreamQuery` already reports a fatal error,
    /// the error may belong to earlier work, so report `SEQ_UNKNOWN`. Otherwise blame `req_seq`.
    fn attribute_immediate_error(&self, gpu: &GpuContext, req_seq: u64) -> u64 {
        if !self.pending_ops.is_empty() {
            if let Err(rc) = gpu.stream_query() {
                if rc != CUDA_ERROR_NOT_READY {
                    return SEQ_UNKNOWN;
                }
            }
        }
        req_seq
    }

    fn is_stuck(&self) -> bool {
        self.last_progress.is_some_and(|t| t.elapsed() >= timeout::STUCK_GPU)
    }

    fn set_fatal(&mut self, err: FatalError) {
        if self.fatal.is_none() {
            self.fatal = Some(err);
            self.last_progress = None;
        }
    }
}

enum PollAbort {
    StuckGpu,
    Io,
}

fn maybe_send_alive(conn: &mut TlsConn, state: &SessionState) -> Result<(), ()> {
    if conn.last_sent().elapsed() >= timeout::ALIVE_EVERY {
        conn.send_frame(&Message::Alive, state.last_completed_seq, 0, Some(deadline_from_now(timeout::DEAD_SERVER)))
            .map_err(|_| ())?;
    }
    Ok(())
}

/// Poll per-op events until all queued GPU work completes, resetting the 60 s stuck-GPU
/// timer every time an op finishes and sending `ALIVE` every 1 s (PROTOCOL.md section 6).
fn wait_stream_idle(
    gpu: &GpuContext,
    conn: &mut TlsConn,
    state: &mut SessionState,
) -> Result<Result<(), (u64, CUresult)>, PollAbort> {
    loop {
        match state.poll_progress(gpu) {
            Ok(true) => return Ok(Ok(())),
            Ok(false) => {
                if state.is_stuck() {
                    say("regraft-server: no GPU work finished for 60 s; closing session");
                    return Err(PollAbort::StuckGpu);
                }
                if maybe_send_alive(conn, state).is_err() {
                    return Err(PollAbort::Io);
                }
                std::thread::sleep(POLL_SLEEP);
            }
            Err(pair) => return Ok(Err(pair)),
        }
    }
}

/// Acquire a 1 MiB pinned host staging buffer for `PUT`, polling with `ALIVE` if all
/// `MAX_PINNED_BUFFERS` are currently in flight on the stream.
fn acquire_pinned_buf(
    gpu: &GpuContext,
    conn: &mut TlsConn,
    state: &mut SessionState,
    req_seq: u64,
) -> Result<Result<PinnedBuf, (u64, CUresult)>, PollAbort> {
    loop {
        if let Err(pair) = state.poll_progress(gpu) {
            return Ok(Err(pair));
        }
        if let Some(buf) = state.pinned_pool.pop() {
            return Ok(Ok(buf));
        }
        if state.pinned_total < MAX_PINNED_BUFFERS {
            match gpu.alloc_pinned(MAX_DATA) {
                Ok(buf) => {
                    state.pinned_total += 1;
                    return Ok(Ok(buf));
                }
                Err(rc) => return Ok(Err((state.attribute_immediate_error(gpu, req_seq), rc))),
            }
        }
        if state.is_stuck() {
            say("regraft-server: no GPU work finished for 60 s while waiting for pinned buffer; closing session");
            return Err(PollAbort::StuckGpu);
        }
        if maybe_send_alive(conn, state).is_err() {
            return Err(PollAbort::Io);
        }
        std::thread::sleep(POLL_SLEEP);
    }
}

/// Wait until fewer than `MAX_PENDING_OPS` are queued.
fn wait_for_room(
    gpu: &GpuContext,
    conn: &mut TlsConn,
    state: &mut SessionState,
) -> Result<Result<(), (u64, CUresult)>, PollAbort> {
    loop {
        if let Err(pair) = state.poll_progress(gpu) {
            return Ok(Err(pair));
        }
        if state.pending_ops.len() < MAX_PENDING_OPS {
            return Ok(Ok(()));
        }
        if state.is_stuck() {
            say("regraft-server: no GPU work finished for 60 s while the queue is full; closing session");
            return Err(PollAbort::StuckGpu);
        }
        if maybe_send_alive(conn, state).is_err() {
            return Err(PollAbort::Io);
        }
        std::thread::sleep(POLL_SLEEP);
    }
}

fn run_command_loop(gpu: &GpuContext, conn: &mut TlsConn) -> i32 {
    let mut state = SessionState::new();

    loop {
        // Read the next frame. While GPU work is unfinished, use bounded 200 ms poll slices
        // so ALIVE heartbeats and the 60 s stuck-GPU timer keep running even mid-frame.
        let (hdr, msg) = loop {
            let deadline = if state.fatal.is_none() && state.has_pending_work() {
                Some(deadline_from_now(FRAME_POLL_SLICE))
            } else {
                None
            };
            match conn.read_frame_step(deadline) {
                Ok(FrameStep::Frame(h, m)) => break (h, m),
                Ok(FrameStep::Eof) => return 0,
                Ok(FrameStep::TimedOut) => match state.poll_progress(gpu) {
                    Ok(true) => {}
                    Ok(false) => {
                        if state.is_stuck() {
                            say("regraft-server: no GPU work finished for 60 s; closing session");
                            return 1;
                        }
                        if maybe_send_alive(conn, &state).is_err() {
                            return 0;
                        }
                    }
                    Err((failed_seq, rc)) => {
                        state.set_fatal(FatalError {
                            failed_seq,
                            domain: Domain::Cuda,
                            code: rc,
                            message: format!("CUDA stream error {rc}"),
                        });
                    }
                },
                Err(IoError::Malformed(m)) => {
                    send_regraft_error(conn, SEQ_UNKNOWN, 0, 0, code::BAD_FRAME, m.to_string());
                    return 1;
                }
                Err(e) => {
                    say(&format!("regraft-server: read_frame error: {e}"));
                    return 0;
                }
            }
        };

        // Check ALIVE timer between requests when work is still pending.
        if state.fatal.is_none() && state.has_pending_work() {
            if maybe_send_alive(conn, &state).is_err() {
                return 0;
            }
        }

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

        if !has_reply && state.pending_ops.len() >= MAX_PENDING_OPS {
            match wait_for_room(gpu, conn, &mut state) {
                Ok(Ok(())) => {}
                Ok(Err((failed_seq, rc))) => {
                    state.set_fatal(FatalError {
                        failed_seq,
                        domain: Domain::Cuda,
                        code: rc,
                        message: format!("CUDA stream error {rc}"),
                    });
                    continue;
                }
                Err(PollAbort::StuckGpu | PollAbort::Io) => return 0,
            }
        }

        match msg {
            Message::Load { module, ptx } => {
                if module <= state.last_module_id {
                    let err = FatalError {
                        failed_seq: req_seq,
                        domain: Domain::Regraft,
                        code: code::BAD_ARGUMENT,
                        message: format!("module ID {module} does not count up from {}", state.last_module_id),
                    };
                    let reply = err.to_message();
                    state.set_fatal(err);
                    if conn.send_frame(&reply, req_seq, chain, Some(deadline_from_now(timeout::DEAD_SERVER))).is_err() {
                        return 0;
                    }
                    state.last_completed_seq = req_seq;
                    continue;
                }

                state.last_module_id = module;

                // Wait for earlier GPU work first so:
                // 1) cuModuleLoadData cannot block ALIVE behind a long kernel queue, and
                // 2) any prior kernel fault is reported as fatal rather than a non-fatal load error.
                match wait_stream_idle(gpu, conn, &mut state) {
                    Ok(Ok(())) => {}
                    Ok(Err((failed_seq, rc))) => {
                        let err = FatalError {
                            failed_seq,
                            domain: Domain::Cuda,
                            code: rc,
                            message: format!("CUDA error {rc} before LOAD"),
                        };
                        let reply = err.to_message();
                        state.set_fatal(err);
                        if conn
                            .send_frame(&reply, req_seq, chain, Some(deadline_from_now(timeout::DEAD_SERVER)))
                            .is_err()
                        {
                            return 0;
                        }
                        state.last_completed_seq = req_seq;
                        continue;
                    }
                    Err(PollAbort::StuckGpu | PollAbort::Io) => return 0,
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

                if state.modules.len() >= MAX_MODULES || state.modules_ptx + ptx.len() > MAX_MODULES_PTX {
                    let reply = Message::Error {
                        failed_seq: req_seq,
                        domain: Domain::Cuda,
                        fatal: false,
                        code: CUDA_ERROR_OUT_OF_MEMORY,
                        message: "this session has loaded too many modules".into(),
                    };
                    if conn.send_frame(&reply, req_seq, chain, Some(deadline_from_now(timeout::DEAD_SERVER))).is_err() {
                        return 0;
                    }
                    state.last_completed_seq = req_seq;
                    continue;
                }

                match gpu.load_module(&ptx) {
                    Ok((loaded_mod, kernels)) => {
                        // Also check if the context entered a fatal error state during/after load.
                        if let Err(rc) = gpu.stream_query() {
                            if rc != CUDA_ERROR_NOT_READY {
                                let err = FatalError {
                                    failed_seq: req_seq,
                                    domain: Domain::Cuda,
                                    code: rc,
                                    message: format!("CUDA context error {rc} after LOAD"),
                                };
                                let reply = err.to_message();
                                state.set_fatal(err);
                                if conn
                                    .send_frame(&reply, req_seq, chain, Some(deadline_from_now(timeout::DEAD_SERVER)))
                                    .is_err()
                                {
                                    return 0;
                                }
                                state.last_completed_seq = req_seq;
                                continue;
                            }
                        }
                        state.modules.insert(module, loaded_mod);
                        state.modules_ptx += ptx.len();
                        let reply = Message::Loaded { module, kernels };
                        if conn
                            .send_frame(&reply, req_seq, chain, Some(deadline_from_now(timeout::DEAD_SERVER)))
                            .is_err()
                        {
                            return 0;
                        }
                    }
                    Err(rc) => {
                        // Check if the stream/context actually has a fatal GPU error rather than a harmless load error.
                        if let Err(ctx_rc) = gpu.stream_query() {
                            if ctx_rc != CUDA_ERROR_NOT_READY {
                                let err = FatalError {
                                    failed_seq: SEQ_UNKNOWN,
                                    domain: Domain::Cuda,
                                    code: ctx_rc,
                                    message: format!("CUDA fatal error {ctx_rc}"),
                                };
                                let reply = err.to_message();
                                state.set_fatal(err);
                                if conn
                                    .send_frame(&reply, req_seq, chain, Some(deadline_from_now(timeout::DEAD_SERVER)))
                                    .is_err()
                                {
                                    return 0;
                                }
                                state.last_completed_seq = req_seq;
                                continue;
                            }
                        }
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
                match gpu.memset(addr, count, value, width).and_then(|()| state.record_op(gpu, req_seq, None)) {
                    Ok(()) => {
                        state.last_completed_seq = req_seq;
                        state.maybe_reap(gpu);
                    }
                    Err(rc) => {
                        let failed_seq = state.attribute_immediate_error(gpu, req_seq);
                        state.set_fatal(FatalError {
                            failed_seq,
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
                let mut pinned = match acquire_pinned_buf(gpu, conn, &mut state, req_seq) {
                    Ok(Ok(buf)) => buf,
                    Ok(Err((failed_seq, rc))) => {
                        state.set_fatal(FatalError {
                            failed_seq,
                            domain: Domain::Cuda,
                            code: rc,
                            message: format!("PUT failed with CUDA error {rc}"),
                        });
                        continue;
                    }
                    Err(PollAbort::StuckGpu | PollAbort::Io) => return 0,
                };
                pinned.write_from(&data);
                match gpu.put_pinned(addr, &pinned, data.len()) {
                    Ok(()) => match state.record_op(gpu, req_seq, Some(pinned)) {
                        Ok(()) => {
                            state.last_completed_seq = req_seq;
                            state.maybe_reap(gpu);
                        }
                        Err(rc) => {
                            let failed_seq = state.attribute_immediate_error(gpu, req_seq);
                            state.set_fatal(FatalError {
                                failed_seq,
                                domain: Domain::Cuda,
                                code: rc,
                                message: format!("PUT event record failed with CUDA error {rc}"),
                            });
                        }
                    },
                    Err(rc) => {
                        state.pinned_pool.push(pinned);
                        let failed_seq = state.attribute_immediate_error(gpu, req_seq);
                        state.set_fatal(FatalError {
                            failed_seq,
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
                match gpu.copy(dst, src, len).and_then(|()| state.record_op(gpu, req_seq, None)) {
                    Ok(()) => {
                        state.last_completed_seq = req_seq;
                        state.maybe_reap(gpu);
                    }
                    Err(rc) => {
                        let failed_seq = state.attribute_immediate_error(gpu, req_seq);
                        state.set_fatal(FatalError {
                            failed_seq,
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
                match gpu
                    .launch(loaded_kernel, grid, block, shared_bytes, &args)
                    .and_then(|()| state.record_op(gpu, req_seq, None))
                {
                    Ok(()) => {
                        state.last_completed_seq = req_seq;
                        state.maybe_reap(gpu);
                    }
                    Err(rc) => {
                        let failed_seq = state.attribute_immediate_error(gpu, req_seq);
                        state.set_fatal(FatalError {
                            failed_seq,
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
                    Ok(Err((failed_seq, rc))) => {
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
        Ok(Err((failed_seq, rc))) => {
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
            if conn.send_frame(&data_msg, req_seq, chain, Some(deadline_from_now(timeout::SEND_DATA))).is_err() {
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
