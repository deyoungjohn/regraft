//! Regraft's wire format, as defined in PROTOCOL.md sections 2 to 5.
//!
//! This crate only turns messages into bytes and back. It does no I/O and checks only what can be
//! checked without session state: sizes, limits, reserved fields and the shape of each payload.

mod wire;
use wire::{Reader, Writer};

pub const VERSION: u32 = 1;
pub const MAGIC: [u8; 8] = *b"REGRAFT\0";
pub const ARENA_BASE: u64 = 0x3000_0000_0000;
pub const ARENA_LEN: u64 = 256 << 20;
pub const DEFAULT_PORT: u16 = 7443;
pub const TLS_NAME: &str = "regraft-server";
pub const MIN_CUDA_VERSION: u32 = 12040;

pub const HEADER_LEN: usize = 24;
pub const MAX_DATA: usize = 1 << 20;
pub const MAX_PTX: usize = 16 << 20;
pub const MAX_PAYLOAD: usize = MAX_PTX + 64;
pub const MAX_ARGS: usize = 32_764;
/// The payload of `HELLO`, which has only fields of fixed size.
pub const HELLO_LEN: usize = 64;

/// `failed_seq` when the server cannot name the request that failed.
pub const SEQ_UNKNOWN: u64 = u64::MAX;

pub mod timeout {
    use std::time::Duration;
    pub const DEAD_SERVER: Duration = Duration::from_secs(10);
    pub const ALIVE_EVERY: Duration = Duration::from_secs(1);
    pub const TCP_CONNECT: Duration = Duration::from_secs(5);
    pub const WELCOME: Duration = Duration::from_secs(20);
    pub const HELLO: Duration = Duration::from_secs(10);
    /// For one `DATA` frame. With 10 s, a client that takes in less than about 105 KB/s could never read 1 MiB.
    pub const SEND_DATA: Duration = Duration::from_secs(60);
    pub const STUCK_GPU: Duration = Duration::from_secs(60);
    pub const CAPTURE_HOLD: Duration = Duration::from_secs(2);
}

/// Error codes in the Regraft domain.
pub mod code {
    pub const BAD_FRAME: u32 = 1;
    pub const BAD_VERSION: u32 = 2;
    pub const BAD_SECRET: u32 = 3;
    pub const NO_ADDRESS: u32 = 4;
    pub const NO_GPU: u32 = 5;
    pub const BUSY: u32 = 6;
    pub const UNSUPPORTED_PTX: u32 = 7;
    pub const BAD_ARGUMENT: u32 = 8;
    pub const INTERNAL: u32 = 9;
}

/// The bytes do not follow PROTOCOL.md.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Malformed(pub &'static str);

impl std::fmt::Display for Malformed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "malformed frame: {}", self.0)
    }
}
impl std::error::Error for Malformed {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub length: u32,
    pub kind: u16,
    pub seq: u64,
    pub chain: u32,
}

impl Header {
    pub fn encode(&self) -> [u8; HEADER_LEN] {
        let mut b = [0; HEADER_LEN];
        b[0..4].copy_from_slice(&self.length.to_le_bytes());
        b[4..6].copy_from_slice(&self.kind.to_le_bytes());
        b[8..16].copy_from_slice(&self.seq.to_le_bytes());
        b[16..20].copy_from_slice(&self.chain.to_le_bytes());
        b
    }

    /// Also rejects a length over the limit, so the caller can safely allocate `length` bytes.
    pub fn decode(b: &[u8; HEADER_LEN]) -> Result<Self, Malformed> {
        let mut r = Reader::new(b);
        let (length, kind, zero, seq, chain, zero2) = (r.u32()?, r.u16()?, r.u16()?, r.u64()?, r.u32()?, r.u32()?);
        if zero != 0 || zero2 != 0 {
            return Err(Malformed("reserved header field is not zero"));
        }
        if length as usize > MAX_PAYLOAD {
            return Err(Malformed("payload is over the limit"));
        }
        Ok(Self { length, kind, seq, chain })
    }
}

/// Running CRC-32 of every frame the shim has sent in a session.
#[derive(Clone, Default)]
pub struct Chain(crc32fast::Hasher);

impl Chain {
    /// Add bytes of a shim frame, header first. They may be added in pieces.
    pub fn add(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }
    pub fn value(&self) -> u32 {
        self.0.clone().finalize()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Kernel {
    pub name: String,
    pub args_len: u32,
    /// Offset and size of each argument.
    pub args: Vec<(u32, u32)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum Domain {
    Cuda = 1,
    Regraft = 2,
}

#[derive(Clone, PartialEq, Eq)]
pub enum Message {
    Hello {
        version: u32,
        secret: [u8; 32],
        base: u64,
        arena_len: u64,
    },
    Load {
        module: u32,
        ptx: Vec<u8>,
    },
    Set {
        addr: u64,
        count: u64,
        value: u32,
        width: u32,
    },
    Put {
        addr: u64,
        data: Vec<u8>,
    },
    Copy {
        dst: u64,
        src: u64,
        len: u64,
    },
    Run {
        module: u32,
        kernel: u32,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        args: Vec<u8>,
    },
    Get {
        addr: u64,
        len: u64,
        digest: bool,
    },
    Checkpoint {
        used_len: u64,
    },
    Sync,
    Welcome {
        version: u32,
        cuda_version: u32,
        base: u64,
        arena_len: u64,
        session: [u8; 16],
        gpu: String,
        driver: String,
    },
    Loaded {
        module: u32,
        kernels: Vec<Kernel>,
    },
    Data {
        offset: u64,
        data: Vec<u8>,
    },
    Done {
        len: u64,
        sha256: [u8; 32],
    },
    Synced,
    Alive,
    Error {
        failed_seq: u64,
        domain: Domain,
        fatal: bool,
        code: u32,
        message: String,
    },
}

/// Leaves out payloads, so that printing a message can never reveal the secret.
impl std::fmt::Debug for Message {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Message(type {:#04x})", self.kind())
    }
}

impl Message {
    pub fn kind(&self) -> u16 {
        match self {
            Self::Hello { .. } => 0x01,
            Self::Load { .. } => 0x02,
            Self::Set { .. } => 0x03,
            Self::Put { .. } => 0x04,
            Self::Copy { .. } => 0x05,
            Self::Run { .. } => 0x06,
            Self::Get { .. } => 0x07,
            Self::Checkpoint { .. } => 0x08,
            Self::Sync => 0x09,
            Self::Welcome { .. } => 0x81,
            Self::Loaded { .. } => 0x82,
            Self::Data { .. } => 0x87,
            Self::Done { .. } => 0x88,
            Self::Synced => 0x89,
            Self::Alive => 0x8E,
            Self::Error { .. } => 0x8F,
        }
    }

    /// The whole frame, header included. Fails if the message breaks a limit.
    pub fn encode(&self, seq: u64, chain: u32) -> Result<Vec<u8>, Malformed> {
        let mut w = Writer(vec![0; HEADER_LEN]);
        match self {
            Self::Hello { version, secret, base, arena_len } => {
                w.bytes(&MAGIC).u32(*version).u32(0).bytes(secret).u64(*base).u64(*arena_len);
            }
            Self::Load { module, ptx } => {
                check_ptx(ptx)?;
                w.u32(*module).bytes(ptx);
            }
            Self::Set { addr, count, value, width } => {
                check_set(*addr, *value, *width)?;
                w.u64(*addr).u64(*count).u32(*value).u32(*width);
            }
            Self::Put { addr: at, data } | Self::Data { offset: at, data } => {
                check_data(data)?;
                w.u64(*at).bytes(data);
            }
            Self::Copy { dst, src, len } => {
                w.u64(*dst).u64(*src).u64(*len);
            }
            Self::Run { module, kernel, grid, block, shared_bytes, args } => {
                check_args(args.len())?;
                w.u32(*module).u32(*kernel);
                for v in grid.iter().chain(block) {
                    w.u32(*v);
                }
                w.u32(*shared_bytes).u32(args.len() as u32).bytes(args);
            }
            Self::Get { addr, len, digest } => {
                w.u64(*addr).u64(*len).u32(*digest as u32).u32(0);
            }
            Self::Checkpoint { used_len } => {
                w.u64(*used_len);
            }
            Self::Sync | Self::Synced | Self::Alive => {}
            Self::Welcome { version, cuda_version, base, arena_len, session, gpu, driver } => {
                w.u32(*version).u32(*cuda_version).u64(*base).u64(*arena_len).bytes(session);
                w.str(gpu)?.str(driver)?;
            }
            Self::Loaded { module, kernels } => {
                check_order(kernels)?;
                w.u32(*module).u32(kernels.len() as u32);
                for k in kernels {
                    w.str(&k.name)?.u32(k.args_len).u32(k.args.len() as u32);
                    for (offset, size) in &k.args {
                        w.u32(*offset).u32(*size);
                    }
                }
            }
            Self::Done { len, sha256 } => {
                w.u64(*len).bytes(sha256);
            }
            Self::Error { failed_seq, domain, fatal, code, message } => {
                w.u64(*failed_seq).u16(*domain as u16).u16(*fatal as u16).u32(*code).str(message)?;
            }
        }
        let mut frame = w.0;
        let length = frame.len() - HEADER_LEN;
        if length > MAX_PAYLOAD {
            return Err(Malformed("payload is over the limit"));
        }
        let header = Header { length: length as u32, kind: self.kind(), seq, chain };
        frame[..HEADER_LEN].copy_from_slice(&header.encode());
        Ok(frame)
    }

    /// Decode a payload whose header has already been read.
    pub fn decode(kind: u16, payload: &[u8]) -> Result<Self, Malformed> {
        let mut r = Reader::new(payload);
        let message = match kind {
            0x01 => {
                if r.array::<8>()? != MAGIC {
                    return Err(Malformed("wrong magic"));
                }
                let version = r.u32()?;
                r.zero()?;
                Self::Hello { version, secret: r.array()?, base: r.u64()?, arena_len: r.u64()? }
            }
            0x02 => {
                let (module, ptx) = (r.u32()?, r.rest().to_vec());
                check_ptx(&ptx)?;
                Self::Load { module, ptx }
            }
            0x03 => {
                let (addr, count, value, width) = (r.u64()?, r.u64()?, r.u32()?, r.u32()?);
                check_set(addr, value, width)?;
                Self::Set { addr, count, value, width }
            }
            0x04 | 0x87 => {
                let (at, data) = (r.u64()?, r.rest().to_vec());
                check_data(&data)?;
                match kind {
                    0x04 => Self::Put { addr: at, data },
                    _ => Self::Data { offset: at, data },
                }
            }
            0x05 => Self::Copy { dst: r.u64()?, src: r.u64()?, len: r.u64()? },
            0x06 => {
                let (module, kernel) = (r.u32()?, r.u32()?);
                let grid = [r.u32()?, r.u32()?, r.u32()?];
                let block = [r.u32()?, r.u32()?, r.u32()?];
                let (shared_bytes, args_len) = (r.u32()?, r.u32()? as usize);
                check_args(args_len)?;
                let args = r.take(args_len)?.to_vec();
                Self::Run { module, kernel, grid, block, shared_bytes, args }
            }
            0x07 => {
                let (addr, len, flags) = (r.u64()?, r.u64()?, r.u32()?);
                r.zero()?;
                if flags > 1 {
                    return Err(Malformed("unknown GET flag"));
                }
                Self::Get { addr, len, digest: flags == 1 }
            }
            0x08 => Self::Checkpoint { used_len: r.u64()? },
            0x09 => Self::Sync,
            0x81 => Self::Welcome {
                version: r.u32()?,
                cuda_version: r.u32()?,
                base: r.u64()?,
                arena_len: r.u64()?,
                session: r.array()?,
                gpu: r.str()?,
                driver: r.str()?,
            },
            0x82 => {
                let (module, count) = (r.u32()?, r.u32()?);
                // Counts come from the peer, so grow the lists as data arrives, not up front.
                let mut kernels = Vec::new();
                for _ in 0..count {
                    let (name, args_len, args_count) = (r.str()?, r.u32()?, r.u32()?);
                    let mut args = Vec::new();
                    for _ in 0..args_count {
                        args.push((r.u32()?, r.u32()?));
                    }
                    kernels.push(Kernel { name, args_len, args });
                }
                check_order(&kernels)?;
                Self::Loaded { module, kernels }
            }
            0x88 => Self::Done { len: r.u64()?, sha256: r.array()? },
            0x89 => Self::Synced,
            0x8E => Self::Alive,
            0x8F => {
                let failed_seq = r.u64()?;
                let domain = match r.u16()? {
                    1 => Domain::Cuda,
                    2 => Domain::Regraft,
                    _ => return Err(Malformed("unknown error domain")),
                };
                let fatal = match r.u16()? {
                    0 => false,
                    1 => true,
                    _ => return Err(Malformed("fatal flag is not 0 or 1")),
                };
                Self::Error { failed_seq, domain, fatal, code: r.u32()?, message: r.str()? }
            }
            _ => return Err(Malformed("unknown message type")),
        };
        r.end()?;
        Ok(message)
    }
}

fn check_ptx(ptx: &[u8]) -> Result<(), Malformed> {
    if ptx.is_empty() || ptx.len() > MAX_PTX || ptx.contains(&0) {
        return Err(Malformed("PTX is empty, too long or holds a zero byte"));
    }
    Ok(())
}

fn check_data(data: &[u8]) -> Result<(), Malformed> {
    if data.is_empty() || data.len() > MAX_DATA {
        return Err(Malformed("data is empty or over 1 MiB"));
    }
    Ok(())
}

fn check_args(len: usize) -> Result<(), Malformed> {
    if len > MAX_ARGS {
        return Err(Malformed("kernel arguments are over the limit"));
    }
    Ok(())
}

fn check_set(addr: u64, value: u32, width: u32) -> Result<(), Malformed> {
    match width {
        1 if value <= 0xFF => Ok(()),
        4 if addr.is_multiple_of(4) => Ok(()),
        _ => Err(Malformed("bad SET width, value or alignment")),
    }
}

fn check_order(kernels: &[Kernel]) -> Result<(), Malformed> {
    if kernels.windows(2).any(|k| k[0].name.as_bytes() >= k[1].name.as_bytes()) {
        return Err(Malformed("kernels are not sorted by name"));
    }
    Ok(())
}
