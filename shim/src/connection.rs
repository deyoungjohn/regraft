//! One session with one GPU server: TLS, framing, timeouts and matching replies to requests.
//!
//! The socket never blocks, so that a server's `ALIVE` messages are read even while sending.

use crate::gate::{Attached, Gate, NoSignal, Side};
use regraft_proto::{code, timeout, Chain, Domain, Header, Message, HEADER_LEN, MAX_DATA, MAX_PAYLOAD, TLS_NAME};
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::io::{ErrorKind, Read};
use std::net::{SocketAddr, ToSocketAddrs};
use std::os::fd::AsRawFd;
use std::sync::Arc;
use std::time::Instant;

pub enum Failure {
    /// The server is dead, or as good as dead.
    Lost(String),
    /// One side does not follow PROTOCOL.md.
    Bug(String),
    /// The server answered with an error.
    Refused(Refusal),
}

pub struct Refusal {
    pub failed_seq: u64,
    pub domain: Domain,
    pub fatal: bool,
    pub code: u32,
    pub message: String,
}

/// Far more than an honest server ever has waiting here: one unfinished frame and a few short replies.
const MAX_UNREAD: usize = 2 * MAX_PAYLOAD;

type Result<T> = std::result::Result<T, Failure>;

fn lost<T>(why: impl std::fmt::Display) -> Result<T> {
    Err(Failure::Lost(why.to_string()))
}
fn bug<T>(why: impl std::fmt::Display) -> Result<T> {
    Err(Failure::Bug(why.to_string()))
}

pub struct Connection {
    socket: socket2::Socket,
    tls: rustls::ClientConnection,
    gate: Arc<Gate>,
    epoch: u64,
    _attached: Attached,
    /// Decrypted bytes, of which the first `taken` are used up.
    inbox: Vec<u8>,
    taken: usize,
    closed: bool,
    last_byte: Instant,
    /// Replaces the silence timer until `WELCOME` has arrived.
    setup_deadline: Option<Instant>,
    seq: u64,
    chain: Chain,
    /// `seq` and expected `chain` of each request that is waiting for a reply.
    waiting: VecDeque<(u64, u32)>,
}

impl Connection {
    /// Connect and finish the TLS handshake.
    pub fn open(
        server: &str,
        tls: &Arc<rustls::ClientConfig>,
        gate: &Arc<Gate>,
        epoch: u64,
        side: Side,
    ) -> Result<Self> {
        let addresses = server.to_socket_addrs().or_else(|e| lost(format!("cannot resolve the name: {e}")))?;
        let mut result = lost("the name has no address");
        for address in addresses {
            result = connect(address, gate, epoch, side);
            if result.is_ok() {
                break;
            }
        }
        let name = TLS_NAME.try_into().expect("the fixed name is a valid DNS name");
        let (socket, attached) = result?;
        let now = Instant::now();
        let mut c = Self {
            socket,
            tls: rustls::ClientConnection::new(tls.clone(), name).or_else(lost)?,
            gate: gate.clone(),
            epoch,
            _attached: attached,
            inbox: Vec::new(),
            taken: 0,
            closed: false,
            last_byte: now,
            setup_deadline: Some(now + timeout::WELCOME),
            seq: 0,
            chain: Chain::default(),
            waiting: VecDeque::new(),
        };
        while c.tls.is_handshaking() {
            c.flush()?;
            if c.tls.is_handshaking() {
                c.wait_for_bytes(now)?;
            }
        }
        Ok(c)
    }

    pub fn setup_done(&mut self) {
        self.setup_deadline = None;
    }

    /// False once a hook has closed this connection.
    pub fn is_current(&self) -> bool {
        self.gate.is_current(self.epoch)
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn next_seq(&self) -> u64 {
        self.seq
    }

    pub fn waiting(&self) -> usize {
        self.waiting.len()
    }

    /// Send a frame that has no reply.
    pub fn post(&mut self, frame: &mut [u8]) -> Result<()> {
        if !self.gate.begin_frame(self.epoch) {
            return lost("closed by a hook");
        }
        frame[8..16].copy_from_slice(&self.seq.to_le_bytes());
        self.seq += 1;
        self.chain.add(frame);
        let result = self.write(frame);
        self.gate.end_frame();
        match result {
            Err(Failure::Lost(why)) => Err(self.last_words(why)),
            other => other,
        }
    }

    /// A server that closes the connection usually says why first. A rejected frame is a bug, not a dead server.
    fn last_words(&mut self, why: String) -> Failure {
        let _ = self.fill();
        while let Ok(Some((_, message))) = self.next_frame() {
            if let Message::Error { domain: Domain::Regraft, code, message, .. } = message {
                return match code {
                    code::BAD_FRAME => Failure::Bug(format!("the server rejected a frame: {message}")),
                    _ => Failure::Lost(format!("server error {code}: {message}")),
                };
            }
        }
        Failure::Lost(why)
    }

    /// Send a request that has a reply.
    pub fn ask(&mut self, frame: &mut [u8]) -> Result<()> {
        self.post(frame)?;
        self.waiting.push_back((self.seq - 1, self.chain.value()));
        Ok(())
    }

    pub fn ask_message(&mut self, message: &Message) -> Result<()> {
        self.ask(&mut encode(message)?)
    }

    /// The next frame that answers the oldest waiting request.
    pub fn reply(&mut self) -> Result<Message> {
        let (header, message) = self.receive()?;
        if let Message::Error { domain: Domain::Regraft, code, message, .. } = &message {
            match *code {
                code::BAD_FRAME => return bug(format!("the server rejected a frame: {message}")),
                code::INTERNAL => return lost(format!("server fault: {message}")),
                _ => {}
            }
        }
        let Some(&(seq, chain)) = self.waiting.front() else { return bug("a reply without a request") };
        // Another copy of this machine may be using the same connection.
        if (header.seq, header.chain) != (seq, chain) {
            return lost("a reply to requests this machine did not send");
        }
        if !matches!(message, Message::Data { .. }) {
            self.waiting.pop_front();
        }
        match message {
            Message::Error { failed_seq, domain, fatal, code, message } => {
                Err(Failure::Refused(Refusal { failed_seq, domain, fatal, code, message }))
            }
            other => Ok(other),
        }
    }

    /// Receive the reply to a `GET` or `CHECKPOINT` of `len` bytes into `out`, and check its hash.
    pub fn read_range(&mut self, len: u64, out: &mut Vec<u8>) -> Result<[u8; 32]> {
        out.clear();
        out.reserve_exact(len as usize);
        let mut hash = Sha256::new();
        loop {
            match self.reply()? {
                Message::Data { offset, data } => {
                    let left = len - out.len() as u64;
                    if offset != out.len() as u64 || data.len() as u64 != left.min(MAX_DATA as u64) {
                        return bug("DATA pieces are out of order or have the wrong size");
                    }
                    hash.update(&data);
                    out.extend_from_slice(&data);
                }
                Message::Done { len: total, sha256 } => {
                    if total != len || out.len() as u64 != len {
                        return bug("DONE does not match the requested length");
                    }
                    if sha256 != <[u8; 32]>::from(hash.finalize()) {
                        return lost("data does not match its SHA-256");
                    }
                    return Ok(sha256);
                }
                _ => return bug("unexpected reply to a read"),
            }
        }
    }

    /// Receive the reply to a `GET` with `DIGEST`.
    pub fn read_digest(&mut self, len: u64) -> Result<[u8; 32]> {
        match self.reply()? {
            Message::Done { len: total, sha256 } if total == len => Ok(sha256),
            _ => bug("unexpected reply to a digest read"),
        }
    }

    pub fn sync(&mut self) -> Result<()> {
        self.ask_message(&Message::Sync)?;
        match self.reply()? {
            Message::Synced => Ok(()),
            _ => bug("unexpected reply to SYNC"),
        }
    }

    fn receive(&mut self) -> Result<(Header, Message)> {
        let start = Instant::now();
        loop {
            if let Some((header, message)) = self.next_frame()? {
                if !matches!(message, Message::Alive) {
                    return Ok((header, message));
                }
            } else {
                self.wait_for_bytes(start)?;
            }
        }
    }

    fn next_frame(&mut self) -> Result<Option<(Header, Message)>> {
        let bytes = &self.inbox[self.taken..];
        let Some(head) = bytes.first_chunk::<HEADER_LEN>() else { return Ok(None) };
        let header = Header::decode(head).or_else(bug)?;
        let end = HEADER_LEN + header.length as usize;
        let Some(payload) = bytes.get(HEADER_LEN..end) else { return Ok(None) };
        let message = Message::decode(header.kind, payload).or_else(bug)?;
        self.taken += end;
        if self.taken == self.inbox.len() {
            self.inbox.clear();
            self.taken = 0;
        } else if self.taken > MAX_DATA {
            self.inbox.drain(..self.taken);
            self.taken = 0;
        }
        Ok(Some((header, message)))
    }

    /// Wait for the server to say something. `since` is when the wait began.
    fn wait_for_bytes(&mut self, since: Instant) -> Result<()> {
        if self.closed {
            return lost("connection closed");
        }
        let limit = self.setup_deadline.unwrap_or(self.last_byte.max(since) + timeout::DEAD_SERVER);
        self.poll(libc::POLLIN, limit)?;
        self.fill()?;
        self.flush()
    }

    fn write(&mut self, mut frame: &[u8]) -> Result<()> {
        use std::io::Write;
        while !frame.is_empty() {
            let n = self.tls.writer().write(frame).or_else(lost)?;
            frame = &frame[n..];
            self.flush()?;
        }
        // Take in what the server sent meanwhile, or a long run without reads would fill its buffers.
        self.fill()?;
        while self.waiting.is_empty() && self.inbox.get(self.taken + 4..self.taken + 6) == Some(&[0x8E, 0]) {
            if self.next_frame()?.is_none() {
                break;
            }
        }
        match self.closed {
            true => lost("connection closed"),
            false => Ok(()),
        }
    }

    /// Give all encrypted bytes to the socket.
    fn flush(&mut self) -> Result<()> {
        let mut last = Instant::now();
        while self.tls.wants_write() {
            match self.tls.write_tls(&mut NoSignal(&self.socket)) {
                Ok(0) => return lost("connection closed"),
                Ok(_) => last = Instant::now(),
                Err(e) if e.kind() == ErrorKind::WouldBlock => {
                    // A server that says ALIVE may read nothing for a while, when its queues are full.
                    let limit = self.setup_deadline.unwrap_or(last.max(self.last_byte) + timeout::DEAD_SERVER);
                    // Once the server has closed its side, its end of file would wake this forever.
                    let events = if self.closed { libc::POLLOUT } else { libc::POLLOUT | libc::POLLIN };
                    self.poll(events, limit)?;
                    self.fill()?;
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return lost(e),
            }
        }
        Ok(())
    }

    /// Take what the socket has now, without waiting.
    fn fill(&mut self) -> Result<()> {
        // Bounded, so that a long reply is handled piece by piece.
        for _ in 0..64 {
            if self.closed {
                break;
            }
            match self.tls.read_tls(&mut &self.socket) {
                Ok(0) => self.closed = true,
                Ok(_) => {
                    self.last_byte = Instant::now();
                    let n = self.tls.process_new_packets().or_else(lost)?.plaintext_bytes_to_read();
                    let old = self.inbox.len();
                    if old - self.taken + n > MAX_UNREAD {
                        return bug("the server sends data that nothing asked for");
                    }
                    self.inbox.resize(old + n, 0);
                    self.tls.reader().read_exact(&mut self.inbox[old..]).or_else(lost)?;
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return lost(e),
            }
        }
        Ok(())
    }

    fn poll(&self, events: i16, limit: Instant) -> Result<()> {
        poll(&self.socket, events, limit)
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        // The gate holds a second handle to the socket, so closing ours alone would not end the session.
        let _ = self.socket.shutdown(std::net::Shutdown::Both);
    }
}

pub fn encode(message: &Message) -> Result<Vec<u8>> {
    message.encode(0, 0).or_else(bug)
}

fn connect(address: SocketAddr, gate: &Arc<Gate>, epoch: u64, side: Side) -> Result<(socket2::Socket, Attached)> {
    use socket2::{Domain, Protocol, Socket, Type};
    let open = || {
        let s = Socket::new(Domain::for_address(address), Type::STREAM, Some(Protocol::TCP))?;
        s.set_tcp_nodelay(true)?;
        s.set_nonblocking(true)?;
        s.try_clone().map(|copy| (s, copy))
    };
    let (socket, copy) = open().or_else(lost)?;
    let Some((attached, started)) = gate.attach(epoch, side, copy, || socket.connect(&address.into())) else {
        return lost("closed by a hook");
    };
    let connected = match started {
        Err(e) if e.raw_os_error() == Some(libc::EINPROGRESS) => {
            poll(&socket, libc::POLLOUT, Instant::now() + timeout::TCP_CONNECT)?;
            socket.take_error().and_then(|e| e.map_or(Ok(()), Err))
        }
        other => other,
    };
    connected.or_else(|e| lost(format!("cannot connect: {e}")))?;
    Ok((socket, attached))
}

fn poll(socket: &socket2::Socket, events: i16, limit: Instant) -> Result<()> {
    let mut p = libc::pollfd { fd: socket.as_raw_fd(), events, revents: 0 };
    loop {
        let left = limit.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return lost("timeout");
        }
        // SAFETY: `p` is one valid pollfd.
        match unsafe { libc::poll(&mut p, 1, left.as_millis() as i32 + 1) } {
            0 => {}
            -1 if std::io::Error::last_os_error().kind() == ErrorKind::Interrupted => {}
            -1 => return lost(std::io::Error::last_os_error()),
            _ => return Ok(()),
        }
    }
}
