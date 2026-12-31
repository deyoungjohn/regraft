//! Regraft's GPU server. See PROTOCOL.md section 7.

mod config;
mod cuda;
mod ptx;
mod session;
mod tls_io;

use config::{load_tls_config, parse_args, Mode, ParentConfig, Secrets};
use session::{MAX_ADDRESS_ATTEMPTS, SOCKET_FD, STATUS_OK, STATUS_PIPE_FD, STATUS_RETRY};
use std::io::Read;
use std::net::{TcpListener, TcpStream};
use std::os::fd::{AsRawFd, FromRawFd, RawFd};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Connections over the session limit that are told `BUSY` at the same time. Any more are closed at once, so that
/// strangers cannot make this process start children without end.
const MAX_BUSY: usize = 16;

fn main() {
    let mode = match parse_args(std::env::args()) {
        Ok(m) => m,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
    };

    let code = match mode {
        Mode::Parent(cfg) => run_parent(cfg),
        Mode::Child(cfg) => session::run_child(cfg),
        Mode::Busy(cfg) => session::run_busy_child(cfg),
    };
    std::process::exit(code);
}

fn run_parent(cfg: ParentConfig) -> i32 {
    // Validate TLS certs, key and secrets up front so misconfiguration fails fast.
    if let Err(e) = load_tls_config(&cfg.cert, &cfg.key) {
        eprintln!("regraft-server: {e}");
        return 1;
    }
    if let Err(e) = Secrets::load(&cfg.secrets) {
        eprintln!("regraft-server: {e}");
        return 1;
    }

    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("regraft-server: cannot locate current executable: {e}");
            return 1;
        }
    };

    let listener = match TcpListener::bind(&cfg.listen) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("regraft-server: cannot bind {}: {e}", cfg.listen);
            return 1;
        }
    };

    let local_addr = listener.local_addr().map(|a| a.to_string()).unwrap_or_else(|_| cfg.listen.clone());
    eprintln!("regraft-server: listening on {local_addr} (max sessions {})", cfg.max_sessions);

    let active = Arc::new(AtomicUsize::new(0));
    let busy = Arc::new(AtomicUsize::new(0));
    let cfg = Arc::new(cfg);
    let exe = Arc::new(exe);
    let parent_pid = std::process::id();

    for incoming in listener.incoming() {
        let stream = match incoming {
            Ok(s) => s,
            Err(e) => {
                eprintln!("regraft-server: accept error: {e}");
                continue;
            }
        };
        let _ = stream.set_nodelay(true);

        // Reserve a session slot atomically; if full, hand off to a lightweight --internal-busy child.
        let got_slot = try_acquire_slot(&active, cfg.max_sessions);
        let cfg_clone = Arc::clone(&cfg);
        let exe_clone = Arc::clone(&exe);
        let active_clone = Arc::clone(&active);

        if got_slot {
            std::thread::spawn(move || {
                // Keep this parent thread alive until the child exits so PR_SET_PDEATHSIG
                // only fires if the parent process itself dies.
                serve_connection(stream, &exe_clone, &cfg_clone, parent_pid);
                active_clone.fetch_sub(1, Ordering::SeqCst);
            });
        } else if try_acquire_slot(&busy, MAX_BUSY) {
            let busy_clone = Arc::clone(&busy);
            std::thread::spawn(move || {
                spawn_busy_child(stream, &exe_clone, &cfg_clone, parent_pid);
                busy_clone.fetch_sub(1, Ordering::SeqCst);
            });
        }
    }
    0
}

fn try_acquire_slot(active: &AtomicUsize, max_sessions: usize) -> bool {
    let mut cur = active.load(Ordering::SeqCst);
    loop {
        if cur >= max_sessions {
            return false;
        }
        match active.compare_exchange(cur, cur + 1, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => return true,
            Err(next) => cur = next,
        }
    }
}

fn make_pipe() -> std::io::Result<(std::fs::File, std::fs::File)> {
    let mut fds = [0 as RawFd; 2];
    let rc = unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) };
    if rc != 0 {
        return Err(std::io::Error::last_os_error());
    }
    unsafe { Ok((std::fs::File::from_raw_fd(fds[0]), std::fs::File::from_raw_fd(fds[1]))) }
}

fn serve_connection(stream: TcpStream, exe: &PathBuf, cfg: &ParentConfig, parent_pid: u32) {
    let sock_fd = stream.as_raw_fd();

    for attempt in 1..=MAX_ADDRESS_ATTEMPTS {
        let (mut pipe_read, pipe_write) = match make_pipe() {
            Ok(p) => p,
            Err(e) => {
                eprintln!("regraft-server: pipe2 failed: {e}");
                return;
            }
        };
        let pipe_write_fd = pipe_write.as_raw_fd();

        let mut cmd = Command::new(exe);
        cmd.arg("--internal-child")
            .arg("--parent-pid")
            .arg(parent_pid.to_string())
            .arg("--attempt")
            .arg(attempt.to_string())
            .arg("--cert")
            .arg(&cfg.cert)
            .arg("--key")
            .arg(&cfg.key)
            .arg("--secrets")
            .arg(&cfg.secrets);

        unsafe {
            cmd.pre_exec(move || {
                // Place accepted socket at fd 3 and status pipe write end at fd 4,
                // clearing FD_CLOEXEC on both so the exec'd child inherits them.
                dup_for_child(sock_fd, pipe_write_fd)?;
                Ok(())
            });
        }

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("regraft-server: failed to spawn child: {e}");
                return;
            }
        };
        // Close parent's copy of write end so EOF is observed if child dies early.
        drop(pipe_write);

        let mut status = [0u8; 1];
        let read_res = pipe_read.read(&mut status);
        drop(pipe_read);

        match read_res {
            Ok(1) if status[0] == STATUS_RETRY => {
                let _ = child.wait();
                continue;
            }
            Ok(1) if status[0] == STATUS_OK => {
                // Child now owns the socket; close parent's copy and wait for child to finish.
                drop(stream);
                let _ = child.wait();
                return;
            }
            _ => {
                let _ = child.wait();
                return;
            }
        }
    }
}

fn spawn_busy_child(stream: TcpStream, exe: &PathBuf, cfg: &ParentConfig, parent_pid: u32) {
    let sock_fd = stream.as_raw_fd();
    let mut cmd = Command::new(exe);
    cmd.arg("--internal-busy")
        .arg("--parent-pid")
        .arg(parent_pid.to_string())
        .arg("--cert")
        .arg(&cfg.cert)
        .arg("--key")
        .arg(&cfg.key)
        .arg("--secrets")
        .arg(&cfg.secrets);

    unsafe {
        cmd.pre_exec(move || {
            if sock_fd != SOCKET_FD {
                if libc::dup2(sock_fd, SOCKET_FD) < 0 {
                    return Err(std::io::Error::last_os_error());
                }
            }
            if libc::fcntl(SOCKET_FD, libc::F_SETFD, 0) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }

    if let Ok(mut child) = cmd.spawn() {
        drop(stream);
        let _ = child.wait();
    }
}

/// Safely move `sock_fd` to `SOCKET_FD` (3) and `pipe_fd` to `STATUS_PIPE_FD` (4)
/// without clobbering either if they overlap with 3 or 4.
unsafe fn dup_for_child(mut sock_fd: RawFd, mut pipe_fd: RawFd) -> std::io::Result<()> {
    if pipe_fd == SOCKET_FD {
        // Above both targets, and closed when the child's program starts.
        let moved = libc::fcntl(pipe_fd, libc::F_DUPFD_CLOEXEC, STATUS_PIPE_FD + 1);
        if moved < 0 {
            return Err(std::io::Error::last_os_error());
        }
        pipe_fd = moved;
    }
    if sock_fd != SOCKET_FD {
        if libc::dup2(sock_fd, SOCKET_FD) < 0 {
            return Err(std::io::Error::last_os_error());
        }
        sock_fd = SOCKET_FD;
    }
    if pipe_fd != STATUS_PIPE_FD {
        if libc::dup2(pipe_fd, STATUS_PIPE_FD) < 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    if libc::fcntl(sock_fd, libc::F_SETFD, 0) < 0 {
        return Err(std::io::Error::last_os_error());
    }
    if libc::fcntl(STATUS_PIPE_FD, libc::F_SETFD, 0) < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}
