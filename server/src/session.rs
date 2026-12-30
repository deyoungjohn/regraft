//! Child session process: PR_SET_PDEATHSIG, pre-TLS arena reservation, and HELLO/WELCOME.

use crate::config::{load_tls_config, BusyConfig, ChildConfig, Secrets};
use crate::cuda::{GpuContext, SetupError};
use crate::tls_io::{deadline_from_now, IoError, TlsConn};
use regraft_proto::{code, timeout, Domain, Message, SEQ_UNKNOWN, VERSION};
use std::io::Write;
use std::os::fd::RawFd;
use std::sync::Arc;

pub const SOCKET_FD: RawFd = 3;
pub const STATUS_PIPE_FD: RawFd = 4;
pub const STATUS_OK: u8 = b'O';
pub const STATUS_RETRY: u8 = b'R';
pub const MAX_ADDRESS_ATTEMPTS: u32 = 5;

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
        gpu: gpu.gpu_name,
        driver: gpu.driver_version,
    };
    if let Err(e) = conn.send_frame(&welcome, 0, chain, Some(deadline_from_now(timeout::HELLO))) {
        eprintln!("regraft-server: failed to send WELCOME: {e}");
        return 1;
    }

    // Wait for the client to close the session (command handling arrives in PR 2).
    match conn.read_frame(None) {
        Ok(None) => 0,
        Ok(Some((h, _))) => {
            let chain = conn.chain_value();
            send_regraft_error(
                &mut conn,
                h.seq,
                h.seq,
                chain,
                code::INTERNAL,
                "GPU commands are not implemented in this build".into(),
            );
            1
        }
        Err(IoError::Malformed(m)) => {
            send_regraft_error(&mut conn, SEQ_UNKNOWN, 0, 0, code::BAD_FRAME, m.to_string());
            1
        }
        Err(_) => 0,
    }
}
