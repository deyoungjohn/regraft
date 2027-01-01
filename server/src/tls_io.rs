//! Non-blocking TLS 1.3 framing with timeouts, `MSG_NOSIGNAL` writes, and running CRC-32 `chain`.

use regraft_proto::{Chain, Header, Malformed, Message, HEADER_LEN, HELLO_LEN, MAX_PAYLOAD};
use std::io::{self, ErrorKind, Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, RawFd};
use std::sync::Arc;
use std::time::{Duration, Instant};
use zeroize::Zeroize;

#[derive(Debug)]
pub enum IoError {
    Timeout,
    Closed,
    Io(io::Error),
    Tls(rustls::Error),
    Malformed(Malformed),
}

impl std::fmt::Display for IoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Timeout => write!(f, "timed out"),
            Self::Closed => write!(f, "connection closed"),
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Tls(e) => write!(f, "TLS error: {e}"),
            Self::Malformed(e) => write!(f, "{e}"),
        }
    }
}

/// Wrapper around `RawFd` that uses `send(..., MSG_NOSIGNAL)` to avoid `SIGPIPE`.
struct NoSigpipeFd(RawFd);

impl Read for NoSigpipeFd {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = unsafe { libc::recv(self.0, buf.as_mut_ptr() as *mut libc::c_void, buf.len(), 0) };
        if n < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(n as usize)
        }
    }
}

impl Write for NoSigpipeFd {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = unsafe { libc::send(self.0, buf.as_ptr() as *const libc::c_void, buf.len(), libc::MSG_NOSIGNAL) };
        if n < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(n as usize)
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Overwrites the buffer that it should read into, and reads nothing.
struct WipeOnly;

impl Read for WipeOnly {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        buf.zeroize();
        Err(ErrorKind::WouldBlock.into())
    }
}

pub struct TlsConn {
    socket: socket2::Socket,
    tls: rustls::ServerConnection,
    inbox: Vec<u8>,
    taken: usize,
    eof: bool,
    chain: Chain,
    last_sent: Instant,
    /// Longest payload taken in. Only `HELLO` fits until the client has shown a secret.
    max_payload: usize,
}

/// Outcome of one non-blocking / bounded-deadline attempt to read the next frame.
pub enum FrameStep {
    Frame(Header, Message),
    Eof,
    TimedOut,
}

impl TlsConn {
    /// Take ownership of an accepted TCP socket fd and perform the TLS 1.3 handshake.
    pub fn accept(fd: RawFd, config: Arc<rustls::ServerConfig>, deadline: Instant) -> Result<Self, IoError> {
        let mut conn = Self::new(fd, config)?;
        while conn.tls.is_handshaking() {
            conn.flush_tls(Some(deadline))?;
            if conn.tls.is_handshaking() {
                conn.read_tls_once(Some(deadline))?;
                // A closed socket always reads as ready, so without this check the loop never ends.
                if conn.eof && conn.tls.is_handshaking() {
                    return Err(IoError::Closed);
                }
            }
        }
        conn.flush_tls(Some(deadline))?;
        Ok(conn)
    }

    fn new(fd: RawFd, config: Arc<rustls::ServerConfig>) -> Result<Self, IoError> {
        let socket = unsafe { socket2::Socket::from_raw_fd(fd) };
        socket.set_tcp_nodelay(true).map_err(IoError::Io)?;
        socket.set_nonblocking(true).map_err(IoError::Io)?;
        // Free session slots within ~60 s if a client vanishes without closing (30s + 3 * 10s),
        // without closing sessions that are merely idle.
        let keepalive =
            socket2::TcpKeepalive::new().with_time(Duration::from_secs(30)).with_interval(Duration::from_secs(10));
        let _ = socket.set_tcp_keepalive(&keepalive);
        let probes: libc::c_int = 3;
        unsafe {
            libc::setsockopt(
                socket.as_raw_fd(),
                libc::IPPROTO_TCP,
                libc::TCP_KEEPCNT,
                &probes as *const libc::c_int as *const libc::c_void,
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            );
        }

        let tls = rustls::ServerConnection::new(config).map_err(IoError::Tls)?;
        Ok(Self {
            socket,
            tls,
            inbox: Vec::new(),
            taken: 0,
            eof: false,
            chain: Chain::default(),
            last_sent: Instant::now(),
            max_payload: HELLO_LEN,
        })
    }

    /// Take frames of any allowed length from here on. Call this only for a client that knows a secret.
    pub fn allow_long_frames(&mut self) {
        self.max_payload = MAX_PAYLOAD;
    }

    pub fn chain_value(&self) -> u32 {
        self.chain.value()
    }

    pub fn last_sent(&self) -> Instant {
        self.last_sent
    }

    /// Try to read one complete frame before `deadline`, preserving any partial bytes in `inbox`
    /// if `deadline` expires so callers can send `ALIVE` and check the stuck-GPU timer mid-frame.
    pub fn read_frame_step(&mut self, deadline: Option<Instant>) -> Result<FrameStep, IoError> {
        loop {
            if let Some((hdr, msg)) = self.try_decode_buffered_frame()? {
                return Ok(FrameStep::Frame(hdr, msg));
            }
            if self.eof {
                if self.available() == 0 {
                    return Ok(FrameStep::Eof);
                }
                return Err(IoError::Closed);
            }
            self.drain_plaintext()?;
            if let Some((hdr, msg)) = self.try_decode_buffered_frame()? {
                return Ok(FrameStep::Frame(hdr, msg));
            }
            if self.eof {
                if self.available() == 0 {
                    return Ok(FrameStep::Eof);
                }
                return Err(IoError::Closed);
            }
            match self.read_tls_once(deadline) {
                Ok(()) => {}
                Err(IoError::Timeout) => return Ok(FrameStep::TimedOut),
                Err(e) => return Err(e),
            }
        }
    }

    /// Read one complete frame, updating the running `chain` CRC-32.
    /// Returns `Ok(None)` if the peer closed the connection cleanly at a frame boundary.
    pub fn read_frame(&mut self, deadline: Option<Instant>) -> Result<Option<(Header, Message)>, IoError> {
        match self.read_frame_step(deadline)? {
            FrameStep::Frame(hdr, msg) => Ok(Some((hdr, msg))),
            FrameStep::Eof => Ok(None),
            FrameStep::TimedOut => Err(IoError::Timeout),
        }
    }

    /// Encode and send a frame, flushing all encrypted bytes to the socket.
    pub fn send_frame(
        &mut self,
        msg: &Message,
        seq: u64,
        chain: u32,
        deadline: Option<Instant>,
    ) -> Result<(), IoError> {
        let bytes = msg.encode(seq, chain).map_err(IoError::Malformed)?;
        let mut rest = bytes.as_slice();
        while !rest.is_empty() {
            let n = self.tls.writer().write(rest).map_err(IoError::Io)?;
            if n == 0 {
                return Err(IoError::Closed);
            }
            rest = &rest[n..];
            self.flush_tls(deadline)?;
        }
        self.last_sent = Instant::now();
        Ok(())
    }

    fn try_decode_buffered_frame(&mut self) -> Result<Option<(Header, Message)>, IoError> {
        if self.available() < HEADER_LEN {
            return Ok(None);
        }
        let hdr_bytes: [u8; HEADER_LEN] =
            self.inbox[self.taken..self.taken + HEADER_LEN].try_into().expect("HEADER_LEN slice");
        let header = Header::decode(&hdr_bytes).map_err(IoError::Malformed)?;
        if header.length as usize > self.max_payload {
            return Err(IoError::Malformed(Malformed("the first frame is longer than HELLO")));
        }
        let total = HEADER_LEN + header.length as usize;
        if self.available() < total {
            return Ok(None);
        }
        let payload = &self.inbox[self.taken + HEADER_LEN..self.taken + total];
        self.chain.add(&hdr_bytes);
        self.chain.add(payload);
        let msg = Message::decode(header.kind, payload).map_err(IoError::Malformed)?;
        self.taken += total;
        self.compact_inbox();
        Ok(Some((header, msg)))
    }

    /// Overwrite the frames already handled. Bytes received after them stay.
    pub fn wipe_received(&mut self) {
        // rustls decrypts inside its own buffer. It offers the unused part of that buffer to the next read.
        let _ = self.tls.read_tls(&mut WipeOnly);
        let rest = self.inbox[self.taken..].to_vec();
        self.inbox.zeroize();
        self.inbox = rest;
        self.taken = 0;
    }

    fn available(&self) -> usize {
        self.inbox.len() - self.taken
    }

    fn compact_inbox(&mut self) {
        if self.taken == self.inbox.len() {
            self.inbox.clear();
            self.taken = 0;
        } else if self.taken >= 64 * 1024 {
            self.inbox.drain(..self.taken);
            self.taken = 0;
        }
    }

    fn drain_plaintext(&mut self) -> Result<(), IoError> {
        let mut buf = [0u8; 16384];
        loop {
            match self.tls.reader().read(&mut buf) {
                Ok(0) => {
                    self.eof = true;
                    return Ok(());
                }
                Ok(n) => self.inbox.extend_from_slice(&buf[..n]),
                Err(e) if e.kind() == ErrorKind::WouldBlock => return Ok(()),
                Err(e) if e.kind() == ErrorKind::UnexpectedEof => {
                    self.eof = true;
                    return Ok(());
                }
                Err(e) => return Err(IoError::Io(e)),
            }
        }
    }

    fn read_tls_once(&mut self, deadline: Option<Instant>) -> Result<(), IoError> {
        let fd = self.socket.as_raw_fd();
        loop {
            // Checked on every turn, because `poll_fd` is skipped while bytes keep arriving.
            if deadline.is_some_and(|d| Instant::now() >= d) {
                return Err(IoError::Timeout);
            }
            let mut reader = NoSigpipeFd(fd);
            match self.tls.read_tls(&mut reader) {
                Ok(0) => {
                    self.eof = true;
                    return Ok(());
                }
                Ok(_) => {
                    let state = self.tls.process_new_packets().map_err(IoError::Tls)?;
                    if state.peer_has_closed() {
                        self.eof = true;
                    }
                    // Flush any TLS response packets (e.g. close_notify or key updates).
                    if self.tls.wants_write() {
                        let _ = self.try_write_tls_nonblocking();
                    }
                    return Ok(());
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => {
                    self.poll_fd(libc::POLLIN, deadline)?;
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(IoError::Io(e)),
            }
        }
    }

    fn try_write_tls_nonblocking(&mut self) -> Result<(), IoError> {
        let mut writer = NoSigpipeFd(self.socket.as_raw_fd());
        while self.tls.wants_write() {
            match self.tls.write_tls(&mut writer) {
                Ok(0) => return Err(IoError::Closed),
                Ok(_) => {}
                Err(e) if e.kind() == ErrorKind::WouldBlock => return Ok(()),
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(IoError::Io(e)),
            }
        }
        Ok(())
    }

    fn flush_tls(&mut self, deadline: Option<Instant>) -> Result<(), IoError> {
        let fd = self.socket.as_raw_fd();
        while self.tls.wants_write() {
            // Checked on every turn, because `poll_fd` is skipped while the socket keeps accepting a little.
            if deadline.is_some_and(|d| Instant::now() >= d) {
                return Err(IoError::Timeout);
            }
            let mut writer = NoSigpipeFd(fd);
            match self.tls.write_tls(&mut writer) {
                Ok(0) => return Err(IoError::Closed),
                Ok(_) => {}
                Err(e) if e.kind() == ErrorKind::WouldBlock => {
                    self.poll_fd(libc::POLLOUT, deadline)?;
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(IoError::Io(e)),
            }
        }
        Ok(())
    }

    fn poll_fd(&self, events: i16, deadline: Option<Instant>) -> Result<(), IoError> {
        let timeout_ms: i32 = match deadline {
            None => -1,
            Some(dl) => {
                let now = Instant::now();
                if now >= dl {
                    return Err(IoError::Timeout);
                }
                let rem = dl.duration_since(now);
                rem.as_millis().min(i32::MAX as u128).max(1) as i32
            }
        };
        let mut pfd = libc::pollfd { fd: self.socket.as_raw_fd(), events, revents: 0 };
        loop {
            let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
            if rc > 0 {
                return Ok(());
            } else if rc == 0 {
                return Err(IoError::Timeout);
            } else {
                let err = io::Error::last_os_error();
                if err.kind() == ErrorKind::Interrupted {
                    if let Some(dl) = deadline {
                        if Instant::now() >= dl {
                            return Err(IoError::Timeout);
                        }
                    }
                    continue;
                }
                return Err(IoError::Io(err));
            }
        }
    }
}

/// Helper to create a deadline `dur` from now.
pub fn deadline_from_now(dur: Duration) -> Instant {
    Instant::now() + dur
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{Shutdown, TcpListener, TcpStream};
    use std::os::fd::IntoRawFd;
    use std::sync::mpsc;

    /// These tests end before the server needs a certificate.
    #[derive(Debug)]
    struct NoCertificate;

    impl rustls::server::ResolvesServerCert for NoCertificate {
        fn resolve(&self, _: rustls::server::ClientHello<'_>) -> Option<Arc<rustls::sign::CertifiedKey>> {
            None
        }
    }

    fn test_config() -> rustls::ServerConfig {
        #[allow(deprecated)]
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        rustls::ServerConfig::builder_with_provider(provider)
            .with_protocol_versions(&[&rustls::version::TLS13])
            .unwrap()
            .with_no_client_auth()
            .with_cert_resolver(Arc::new(NoCertificate))
    }

    /// Run `accept` on a connection prepared by `client`. Fails instead of hanging if it does not return.
    fn accept_after(client: impl FnOnce(&mut TcpStream), limit: Duration) -> Result<(), IoError> {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut stream = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (accepted, _) = listener.accept().unwrap();
        client(&mut stream);

        let config = test_config();

        let (sender, receiver) = mpsc::channel();
        std::thread::spawn(move || {
            let result = TlsConn::accept(accepted.into_raw_fd(), Arc::new(config), deadline_from_now(limit));
            let _ = sender.send(result.map(|_| ()));
        });
        receiver.recv_timeout(Duration::from_secs(5)).expect("accept did not return")
    }

    #[test]
    fn sending_also_ends_at_the_deadline() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let _client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (accepted, _) = listener.accept().unwrap();
        let config = Arc::new(test_config());
        let mut conn = TlsConn::new(accepted.into_raw_fd(), config).unwrap();
        // The socket accepts this at once, so only the check before each write can end it.
        conn.tls.send_close_notify();
        assert!(matches!(conn.flush_tls(Some(Instant::now())), Err(IoError::Timeout)));
        assert!(conn.flush_tls(None).is_ok());
    }

    #[test]
    fn a_client_that_closes_during_the_handshake_ends_it() {
        // Nothing sent, then the start of a TLS record that promises 256 bytes.
        for sent in [&[][..], &[0x16, 3, 1, 1, 0, 1]] {
            let close = |s: &mut TcpStream| {
                s.write_all(sent).unwrap();
                s.shutdown(Shutdown::Write).unwrap();
            };
            assert!(matches!(accept_after(close, Duration::from_secs(60)), Err(IoError::Closed)));
        }
    }

    #[test]
    fn the_handshake_deadline_holds_even_when_bytes_are_ready() {
        // A closed socket is always ready to read, so only the deadline check can return `Timeout` here.
        let close = |s: &mut TcpStream| s.shutdown(Shutdown::Write).unwrap();
        assert!(matches!(accept_after(close, Duration::ZERO), Err(IoError::Timeout)));
        assert!(matches!(accept_after(|_| (), Duration::from_millis(100)), Err(IoError::Timeout)));
    }
}
