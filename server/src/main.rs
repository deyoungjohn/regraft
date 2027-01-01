//! Regraft's GPU server. See PROTOCOL.md section 7.

mod config;
mod cuda;
mod log;
mod ptx;
mod session;
mod strangers;
mod tls_io;

use config::{load_tls_config, parse_args, Mode, ParentConfig, Secrets};
use log::{say, StrangerLog};
use session::{ASK_SLOT, CONTROL_FD, FAILED, SLOT_BUSY, SLOT_YOURS, SOCKET_FD};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use strangers::Strangers;

fn main() {
    let mode = match parse_args(std::env::args()) {
        Ok(m) => m,
        Err(msg) => {
            say(&msg);
            std::process::exit(2);
        }
    };

    let code = match mode {
        Mode::Parent(cfg) => run_parent(cfg),
        Mode::Child(cfg) => session::run_child(cfg),
    };
    std::process::exit(code);
}

/// What the threads that look after the children share.
struct Shared {
    cfg: ParentConfig,
    exe: std::path::PathBuf,
    /// Sessions whose client has shown a secret.
    active: AtomicUsize,
    strangers: Strangers,
    log: StrangerLog,
}

fn run_parent(cfg: ParentConfig) -> i32 {
    // Validate TLS certs, key and secrets up front so misconfiguration fails fast.
    if let Err(e) = load_tls_config(&cfg.cert, &cfg.key) {
        say(&format!("regraft-server: {e}"));
        return 1;
    }
    if let Err(e) = Secrets::load(&cfg.secrets) {
        say(&format!("regraft-server: {e}"));
        return 1;
    }

    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => {
            say(&format!("regraft-server: cannot locate current executable: {e}"));
            return 1;
        }
    };

    let listener = match TcpListener::bind(&cfg.listen) {
        Ok(l) => l,
        Err(e) => {
            say(&format!("regraft-server: cannot bind {}: {e}", cfg.listen));
            return 1;
        }
    };

    let local_addr = listener.local_addr().map(|a| a.to_string()).unwrap_or_else(|_| cfg.listen.clone());
    say(&format!("regraft-server: listening on {local_addr} (max sessions {})", cfg.max_sessions));

    let shared = Arc::new(Shared {
        cfg,
        exe,
        active: AtomicUsize::new(0),
        strangers: Strangers::default(),
        log: StrangerLog::default(),
    });

    for incoming in listener.incoming() {
        let stream = match incoming {
            Ok(s) => s,
            Err(e) => {
                shared.log.say(&format!("regraft-server: accept error: {e}"));
                // Such as too many open files, which trying again at once would not change.
                std::thread::sleep(std::time::Duration::from_millis(50));
                continue;
            }
        };
        let _ = stream.set_nodelay(true);
        let Some(ticket) = shared.strangers.admit(&stream) else { continue };
        let for_thread = Arc::clone(&shared);
        // The thread lives as long as the child, because PR_SET_PDEATHSIG fires when the thread that made it ends.
        let started = std::thread::Builder::new().spawn(move || {
            if let Err(e) = serve_connection(stream, ticket, &for_thread) {
                for_thread.log.say(&format!("regraft-server: cannot serve a connection: {e}"));
            }
            for_thread.strangers.ended(ticket);
        });
        if let Err(e) = started {
            shared.log.say(&format!("regraft-server: cannot start a thread: {e}"));
            shared.strangers.ended(ticket);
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

/// Start a child for the connection, and give it a session slot once it says that its client knows a secret.
fn serve_connection(stream: TcpStream, ticket: u64, shared: &Shared) -> std::io::Result<()> {
    let (mut control, childs_end) = UnixStream::pair()?;
    let mut child = spawn_child(&stream, &childs_end, &shared.exe, &shared.cfg)?;
    // The child has its own copies. Ours would keep the connection open after its death.
    drop((stream, childs_end));

    let mut asked = [0u8];
    let known = matches!(control.read(&mut asked), Ok(1)) && asked[0] == ASK_SLOT;
    if !known {
        if asked[0] == FAILED {
            let mut why = Vec::new();
            let _ = control.take(300).read_to_end(&mut why);
            shared.log.say(&format!("regraft-server: {}", String::from_utf8_lossy(&why)));
        }
        let _ = child.wait();
        return Ok(());
    }
    shared.strangers.ended(ticket);
    let got_slot = try_acquire_slot(&shared.active, shared.cfg.max_sessions);
    let _ = control.write_all(&[if got_slot { SLOT_YOURS } else { SLOT_BUSY }]);
    let _ = child.wait();
    if got_slot {
        shared.active.fetch_sub(1, Ordering::SeqCst);
    }
    Ok(())
}

fn spawn_child(
    stream: &TcpStream,
    control: &UnixStream,
    exe: &Path,
    cfg: &ParentConfig,
) -> std::io::Result<std::process::Child> {
    let (socket_fd, control_fd) = (stream.as_raw_fd(), control.as_raw_fd());
    let mut cmd = Command::new(exe);
    cmd.arg("--internal-child").arg("--parent-pid").arg(std::process::id().to_string());
    cmd.arg("--cert").arg(&cfg.cert).arg("--key").arg(&cfg.key).arg("--secrets").arg(&cfg.secrets);
    // SAFETY: `dup_for_child` makes only system calls, which are allowed between fork and exec.
    unsafe { cmd.pre_exec(move || dup_for_child(socket_fd, control_fd)) };
    cmd.spawn()
}

/// Safely move `sock_fd` to `SOCKET_FD` (3) and `control_fd` to `CONTROL_FD` (4)
/// so that the child inherits both, without clobbering either if they overlap with 3 or 4.
unsafe fn dup_for_child(mut sock_fd: RawFd, mut control_fd: RawFd) -> std::io::Result<()> {
    if control_fd == SOCKET_FD {
        // Above both targets, and closed when the child's program starts.
        let moved = libc::fcntl(control_fd, libc::F_DUPFD_CLOEXEC, CONTROL_FD + 1);
        if moved < 0 {
            return Err(std::io::Error::last_os_error());
        }
        control_fd = moved;
    }
    if sock_fd != SOCKET_FD {
        if libc::dup2(sock_fd, SOCKET_FD) < 0 {
            return Err(std::io::Error::last_os_error());
        }
        sock_fd = SOCKET_FD;
    }
    if control_fd != CONTROL_FD {
        if libc::dup2(control_fd, CONTROL_FD) < 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    if libc::fcntl(sock_fd, libc::F_SETFD, 0) < 0 {
        return Err(std::io::Error::last_os_error());
    }
    if libc::fcntl(CONTROL_FD, libc::F_SETFD, 0) < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}
