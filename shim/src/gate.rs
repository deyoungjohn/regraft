//! Decides when a connection may exist, so that no copy of the machine ever holds a live one.
//! See PROTOCOL.md section 9.
//!
//! The hook thread works only on the gate. The calling thread may be waiting for a long reply while
//! it holds everything else.

use regraft_proto::timeout::CAPTURE_HOLD;
use std::hash::{BuildHasher, Hasher, RandomState};
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

const FINISH_FRAME: Duration = Duration::from_secs(3);
/// Room for `move` and a long host name.
const MAX_LINE: usize = 300;

/// Whose connection it is.
#[derive(Clone, Copy, PartialEq)]
pub enum Side {
    Program,
    /// The second server that follows the program.
    Copy,
}

#[derive(Default)]
pub struct Gate {
    state: Mutex<State>,
    changed: Condvar,
}

#[derive(Default)]
struct State {
    /// Goes up with every hook. A connection belongs to the epoch it was opened in.
    epoch: u64,
    closing: bool,
    /// Connections that are sending a frame now.
    sending: u32,
    hold_until: Option<Instant>,
    /// At most one for the program and one for a second server.
    sockets: Vec<(u64, Side, socket2::Socket)>,
    next_id: u64,
}

impl State {
    fn hold_left(&self) -> Option<Duration> {
        self.hold_until.and_then(|t| t.checked_duration_since(Instant::now())).filter(|d| !d.is_zero())
    }
    fn is_shut(&self) -> bool {
        self.closing || self.hold_left().is_some()
    }
    fn disconnect(&mut self) {
        for (_, _, socket) in self.sockets.drain(..) {
            let _ = socket.shutdown(std::net::Shutdown::Both);
        }
    }
}

impl Gate {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Wait until a connection may be opened, and return the epoch it will belong to.
    pub fn wait_open(&self) -> u64 {
        let mut s = self.lock();
        while s.is_shut() {
            let wait = s.hold_left().unwrap_or(FINISH_FRAME);
            s = self.changed.wait_timeout(s, wait).unwrap_or_else(|e| e.into_inner()).0;
        }
        s.epoch
    }

    pub fn is_shut(&self) -> bool {
        self.lock().is_shut()
    }

    pub fn is_current(&self, epoch: u64) -> bool {
        self.lock().epoch == epoch
    }

    /// Hand over a socket before it connects, so that a hook can close it at any moment.
    /// `connect` starts the connection, without waiting for it. It runs under the lock, because Linux ignores a shutdown
    /// that comes before it: a hook in between would leave a connection that nothing closes.
    pub fn attach<T>(
        self: &Arc<Self>,
        epoch: u64,
        side: Side,
        socket: socket2::Socket,
        connect: impl FnOnce() -> T,
    ) -> Option<(Attached, T)> {
        let mut s = self.lock();
        if s.epoch != epoch || s.is_shut() {
            return None;
        }
        s.next_id += 1;
        let id = s.next_id;
        s.sockets.push((id, side, socket));
        let result = connect();
        drop(s);
        Some((Attached { gate: self.clone(), id }, result))
    }

    /// Close the connection to the second server, if there is one. Unlike a hook, this allows a new one at once.
    pub fn cut_copy(&self) {
        for (_, side, socket) in &self.lock().sockets {
            if *side == Side::Copy {
                let _ = socket.shutdown(std::net::Shutdown::Both);
            }
        }
    }

    pub fn begin_frame(&self, epoch: u64) -> bool {
        let mut s = self.lock();
        let allowed = s.epoch == epoch;
        s.sending += allowed as u32;
        allowed
    }

    pub fn end_frame(&self) {
        self.lock().sending -= 1;
        self.changed.notify_all();
    }

    fn before_capture(&self) {
        let mut s = self.lock();
        s.epoch += 1;
        s.closing = true;
        s = self.changed.wait_timeout_while(s, FINISH_FRAME, |s| s.sending > 0).unwrap_or_else(|e| e.into_inner()).0;
        s.disconnect();
        s.closing = false;
        s.hold_until = Some(Instant::now() + CAPTURE_HOLD);
        self.changed.notify_all();
    }

    fn resume(&self) {
        let mut s = self.lock();
        s.epoch += 1;
        s.disconnect();
        s.hold_until = None;
        self.changed.notify_all();
    }

    /// Start the thread that answers `regraft-guest`.
    /// `order` answers every line that is not a hook, or gives none.
    pub fn listen(
        self: &Arc<Self>,
        run_dir: &Path,
        order: impl Fn(&str) -> Option<String> + Send + 'static,
    ) -> std::io::Result<()> {
        std::fs::create_dir_all(run_dir)?;
        let pid = std::process::id();
        let path = run_dir.join(format!("{pid}.sock"));
        // Left by a dead process with a reused ID, or made by another user to take the name. Only root can remove the
        // second kind, so then this process takes a name that nobody can guess.
        let _ = std::fs::remove_file(&path);
        let listener = match bind_private(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {
                let random = RandomState::new().build_hasher().finish();
                bind_private(&run_dir.join(format!("{pid}-{random:016x}.sock")))?
            }
            bound => bound?,
        };
        let gate = self.clone();
        spawn("regraft-hooks", move || {
            for stream in listener.incoming() {
                match stream {
                    Ok(stream) => gate.serve(stream, &order),
                    Err(_) => std::thread::sleep(Duration::from_millis(100)),
                }
            }
        })
    }

    fn serve(&self, mut stream: UnixStream, order: impl Fn(&str) -> Option<String>) {
        const READ_LINE: Duration = Duration::from_millis(500);
        let _ = stream.set_read_timeout(Some(READ_LINE));
        let start = Instant::now();
        let (mut line, mut byte) = (Vec::new(), [0]);
        while line.len() < MAX_LINE
            && start.elapsed() < READ_LINE
            && matches!(stream.read(&mut byte), Ok(1))
            && byte[0] != b'\n'
        {
            line.push(byte[0]);
        }
        match line.as_slice() {
            b"before-capture" => self.before_capture(),
            b"after-start-from-point" | b"after-wake" => self.resume(),
            other => {
                if let Some(answer) = std::str::from_utf8(other).ok().and_then(order) {
                    let _ = NoSignal(&stream).write_all(format!("{answer}\n").as_bytes());
                }
                return;
            }
        }
        let _ = NoSignal(&stream).write_all(b"ok\n");
    }
}

/// Keeps a socket within reach of the hooks for as long as its connection lives.
pub struct Attached {
    gate: Arc<Gate>,
    id: u64,
}

impl Drop for Attached {
    fn drop(&mut self) {
        self.gate.lock().sockets.retain(|(id, ..)| *id != self.id);
    }
}

/// Whatever the program's umask is, only its own user and root may send hooks. The socket gets its mode before it gets
/// its file, which Linux then makes with that mode. A `chmod` after `bind` would leave a moment to connect in between.
fn bind_private(path: &Path) -> std::io::Result<UnixListener> {
    let socket = socket2::Socket::new(socket2::Domain::UNIX, socket2::Type::STREAM, None)?;
    // SAFETY: the socket is open.
    if unsafe { libc::fchmod(socket.as_raw_fd(), 0o600) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    socket.bind(&socket2::SockAddr::unix(path)?)?;
    socket.listen(128)?;
    Ok(std::os::fd::OwnedFd::from(socket).into())
}

/// Writes to a socket without raising SIGPIPE, which would kill a host program written in C.
pub struct NoSignal<'a, S>(pub &'a S);

impl<S: AsRawFd> Write for NoSignal<'_, S> {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        // SAFETY: the pointer and length describe `b`.
        match unsafe { libc::send(self.0.as_raw_fd(), b.as_ptr().cast(), b.len(), libc::MSG_NOSIGNAL) } {
            -1 => Err(std::io::Error::last_os_error()),
            n => Ok(n as usize),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Start a thread that lives as long as the program.
pub fn spawn(name: &str, work: impl FnOnce() + Send + 'static) -> std::io::Result<()> {
    let old = block_signals();
    let thread = std::thread::Builder::new().name(name.into()).spawn(work);
    restore_signals(&old);
    thread.map(drop)
}

/// The program's signal handlers must not run on our thread, so it starts with all signals blocked.
fn block_signals() -> libc::sigset_t {
    // SAFETY: both sets are initialised before they are read.
    unsafe {
        let (mut all, mut old) = (std::mem::zeroed(), std::mem::zeroed());
        libc::sigfillset(&mut all);
        libc::pthread_sigmask(libc::SIG_SETMASK, &all, &mut old);
        old
    }
}

fn restore_signals(old: &libc::sigset_t) {
    // SAFETY: `old` came from `block_signals`.
    unsafe { libc::pthread_sigmask(libc::SIG_SETMASK, old, std::ptr::null_mut()) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn hooks_arrive_although_the_usual_name_is_taken() {
        let dir = std::env::temp_dir().join(format!("regraft-shim-{}-taken", std::process::id()));
        // Like another user's file, a folder cannot be removed as a file, and `bind` finds it in use.
        let taken = dir.join(format!("{}.sock", std::process::id()));
        std::fs::create_dir_all(&taken).unwrap();
        let listening = Arc::new(Gate::default()).listen(&dir, |_| None);
        let files: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|f| f.unwrap().path()).collect();
        let other = files.iter().find(|path| **path != taken).cloned();
        let answer = other.map(|path| {
            let mut stream = UnixStream::connect(path).unwrap();
            stream.write_all(b"after-wake\n").unwrap();
            let mut answer = String::new();
            stream.read_to_string(&mut answer).unwrap();
            answer
        });
        std::fs::remove_dir_all(&dir).unwrap();
        listening.unwrap();
        assert_eq!(answer.as_deref(), Some("ok\n"));
    }

    #[test]
    fn the_hook_socket_is_never_open_to_others() {
        let path = std::env::temp_dir().join(format!("regraft-shim-{}-private.sock", std::process::id()));
        // SAFETY: this call only swaps a number.
        let old = unsafe { libc::umask(0) };
        let listener = bind_private(&path);
        // SAFETY: as above.
        unsafe { libc::umask(old) };
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        std::fs::remove_file(&path).unwrap();
        listener.unwrap();
        assert_eq!(mode & 0o777, 0o600);
    }
}
