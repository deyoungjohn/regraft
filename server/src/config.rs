//! Command-line arguments, TLS 1.3 setup and secret verification. See PROTOCOL.md sections 1 and 7.

use rustls::pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer};
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use subtle::ConstantTimeEq;
use zeroize::Zeroizing;

pub const DEFAULT_LISTEN: &str = "0.0.0.0:7443";
pub const DEFAULT_MAX_SESSIONS: usize = 8;

/// Mode of the `regraft-server` binary.
pub enum Mode {
    Parent(ParentConfig),
    Child(ChildConfig),
}

#[derive(Clone)]
pub struct ParentConfig {
    pub listen: String,
    pub cert: PathBuf,
    pub key: PathBuf,
    pub secrets: PathBuf,
    pub max_sessions: usize,
}

pub struct ChildConfig {
    pub parent_pid: u32,
    pub cert: PathBuf,
    pub key: PathBuf,
    pub secrets: PathBuf,
}

pub fn parse_args(args: impl Iterator<Item = String>) -> Result<Mode, String> {
    let mut args = args.skip(1);
    let mut listen: Option<String> = None;
    let mut cert: Option<PathBuf> = None;
    let mut key: Option<PathBuf> = None;
    let mut secrets: Option<PathBuf> = None;
    let mut max_sessions: usize = DEFAULT_MAX_SESSIONS;

    let mut is_child = false;
    let mut parent_pid: Option<u32> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--listen" => {
                listen = Some(args.next().ok_or("--listen requires an address")?);
            }
            "--cert" => {
                cert = Some(PathBuf::from(args.next().ok_or("--cert requires a file path")?));
            }
            "--key" => {
                key = Some(PathBuf::from(args.next().ok_or("--key requires a file path")?));
            }
            "--secrets" => {
                secrets = Some(PathBuf::from(args.next().ok_or("--secrets requires a file path")?));
            }
            "--max-sessions" => {
                let raw = args.next().ok_or("--max-sessions requires a number")?;
                let parsed: usize = raw.parse().map_err(|_| "--max-sessions must be a positive integer")?;
                if parsed == 0 {
                    return Err("--max-sessions must be at least 1".into());
                }
                max_sessions = parsed;
            }
            "--internal-child" => is_child = true,
            "--parent-pid" => {
                let raw = args.next().ok_or("--parent-pid requires a PID")?;
                parent_pid = Some(raw.parse().map_err(|_| "--parent-pid must be a number")?);
            }
            "-h" | "--help" => {
                return Err(usage());
            }
            other => {
                return Err(format!("unknown argument: {other}\n{}", usage()));
            }
        }
    }

    let cert = cert.ok_or_else(|| format!("missing --cert\n{}", usage()))?;
    let key = key.ok_or_else(|| format!("missing --key\n{}", usage()))?;
    let secrets = secrets.ok_or_else(|| format!("missing --secrets\n{}", usage()))?;

    if is_child {
        let parent_pid = parent_pid.ok_or("missing --parent-pid for internal child")?;
        return Ok(Mode::Child(ChildConfig { parent_pid, cert, key, secrets }));
    }

    Ok(Mode::Parent(ParentConfig {
        listen: listen.unwrap_or_else(|| DEFAULT_LISTEN.to_owned()),
        cert,
        key,
        secrets,
        max_sessions,
    }))
}

pub fn usage() -> String {
    "Usage: regraft-server --listen 0.0.0.0:7443 --cert FILE --key FILE --secrets FILE [--max-sessions 8]".into()
}

/// Load TLS 1.3-only server configuration from PEM certificate chain and private key files.
pub fn load_tls_config(cert_path: &PathBuf, key_path: &PathBuf) -> Result<Arc<rustls::ServerConfig>, String> {
    let certs: Vec<CertificateDer<'static>> = CertificateDer::pem_file_iter(cert_path)
        .map_err(|e| format!("cannot read certificate file {}: {e}", cert_path.display()))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("invalid certificate in {}: {e}", cert_path.display()))?;
    if certs.is_empty() {
        return Err(format!("certificate file {} contains no certificates", cert_path.display()));
    }

    let key = PrivateKeyDer::from_pem_slice(read_private(key_path)?.as_bytes())
        .map_err(|e| format!("cannot read private key file {}: {e}", key_path.display()))?;

    // ring asks the OS for randomness on every handshake (PROTOCOL.md section 1).
    #[allow(deprecated)]
    let provider = rustls::crypto::ring::default_provider();
    let mut config = rustls::ServerConfig::builder_with_provider(Arc::new(provider))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| format!("cannot configure TLS 1.3: {e}"))?
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .map_err(|e| format!("invalid certificate or key: {e}"))?;

    // Every connection has its own process, so a ticket could never be used.
    config.send_tls13_tickets = 0;

    Ok(Arc::new(config))
}

/// Read a key or secrets file. Refuses one that others can read, or that the group can change. The group may read it, so
/// that root can own the file while the server runs as another user.
fn read_private(path: &Path) -> Result<Zeroizing<String>, String> {
    let bad = |e| format!("cannot read {}: {e}", path.display());
    // The mode is that of the file that is read, even if another one takes its place now.
    let mut file = File::open(path).map_err(bad)?;
    let mode = file.metadata().map_err(bad)?.permissions().mode();
    if mode & 0o027 != 0 {
        return Err(format!("{} is open to other users (mode {:o}). Run: chmod 600", path.display(), mode & 0o777));
    }
    let mut text = Zeroizing::new(String::new());
    file.read_to_string(&mut text).map_err(bad)?;
    Ok(text)
}

/// Set of valid 32-byte secrets loaded from `--secrets`. Overwritten in memory when dropped.
pub struct Secrets(Vec<Zeroizing<[u8; 32]>>);

impl Secrets {
    /// Load secrets from file: one 64-hex-digit secret per line; blank lines and `#` comments ignored.
    /// Error messages never quote any secret bytes.
    pub fn load(path: &PathBuf) -> Result<Self, String> {
        let text = read_private(path)?;
        // Each secret is written once, straight into its place. A list that grows, or a value that is passed on, would
        // leave copies in memory that nobody overwrites.
        let mut list = Vec::with_capacity(text.lines().count());
        for (idx, raw_line) in text.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            list.push(Zeroizing::new([0u8; 32]));
            parse_hex_secret(line, list.last_mut().expect("just added"))
                .ok_or_else(|| format!("invalid secret on line {} of {}", idx + 1, path.display()))?;
        }
        Ok(Self(list))
    }

    /// Compare `candidate` against all loaded secrets in constant time.
    pub fn verify(&self, candidate: &[u8; 32]) -> bool {
        let mut matched = subtle::Choice::from(0u8);
        for s in &self.0 {
            matched |= s.as_slice().ct_eq(candidate);
        }
        bool::from(matched)
    }
}

fn parse_hex_secret(line: &str, out: &mut [u8; 32]) -> Option<()> {
    let bytes = line.as_bytes();
    if bytes.len() != 64 {
        return None;
    }
    for i in 0..32 {
        let hi = hex_nibble(bytes[2 * i])?;
        let lo = hex_nibble(bytes[2 * i + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Some(())
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_hex_secret_valid_and_invalid() {
        let hex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let mut s = [0u8; 32];
        parse_hex_secret(hex, &mut s).expect("valid 64 hex chars");
        assert_eq!(s[0], 0x01);
        assert_eq!(s[1], 0x23);
        assert_eq!(s[31], 0xef);

        assert!(parse_hex_secret("short", &mut s).is_none());
        assert!(parse_hex_secret(&format!("{hex}00"), &mut s).is_none());
        assert!(parse_hex_secret(&hex.replace('a', "z"), &mut s).is_none());
    }

    #[test]
    fn files_open_to_others_are_refused() {
        let path = std::env::temp_dir().join(format!("regraft-server-{}-secrets", std::process::id()));
        std::fs::write(&path, "ab".repeat(32)).unwrap();
        for (mode, fine) in
            [(0o600, true), (0o400, true), (0o640, true), (0o644, false), (0o660, false), (0o604, false)]
        {
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
            assert_eq!(Secrets::load(&path).is_ok(), fine, "mode {mode:o}");
        }
        std::fs::remove_file(&path).unwrap();
    }

    /// Two files keep changing places at one path: a good one, and one that others can read.
    #[test]
    fn a_file_swapped_after_the_check_is_not_read() {
        let at = |name| std::env::temp_dir().join(format!("regraft-server-{}-{name}", std::process::id()));
        let (path, spare, stop) = (at("swap"), at("swap-spare"), std::sync::atomic::AtomicBool::new(false));
        for (path, mode, text) in [(&path, 0o600, "aa"), (&spare, 0o644, "bb")] {
            std::fs::write(path, text.repeat(32)).unwrap();
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
        }
        let c_path = |p: &std::path::Path| std::ffi::CString::new(p.to_str().unwrap()).unwrap();
        let (a, b) = (c_path(&path), c_path(&spare));
        let read_open_file = std::thread::scope(|threads| {
            threads.spawn(|| {
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    // SAFETY: both are valid strings. This swaps the files in one step.
                    unsafe {
                        libc::renameat2(libc::AT_FDCWD, a.as_ptr(), libc::AT_FDCWD, b.as_ptr(), libc::RENAME_EXCHANGE)
                    };
                }
            });
            let found = (0..100_000).any(|_| Secrets::load(&path).is_ok_and(|s| s.verify(&[0xbb; 32])));
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            found
        });
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_file(&spare).unwrap();
        assert!(!read_open_file, "read a file that others can read");
    }

    #[test]
    fn constant_time_secret_check() {
        let s1 = [0xAA; 32];
        let s2 = [0xBB; 32];
        let wrong = [0xCC; 32];
        let secrets = Secrets(vec![s1.into(), s2.into()]);
        assert!(secrets.verify(&s1));
        assert!(secrets.verify(&s2));
        assert!(!secrets.verify(&wrong));
    }
}
