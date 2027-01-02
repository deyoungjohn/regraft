//! Settings and the stats file. See PROTOCOL.md section 8.

use rustls::pki_types::{pem::PemObject, CertificateDer};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{Read as _, Write as _};
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use zeroize::Zeroizing;

pub struct Config {
    pub servers: Vec<String>,
    pub tls: Tls,
    /// Stays in memory, because every rebuild needs it.
    pub secret: Zeroizing<[u8; 32]>,
    pub log_limit: usize,
    pub log_on: bool,
    /// Checkpoint once the oldest log entry is this old. `None` leaves only the size limit.
    pub checkpoint_age: Option<Duration>,
    /// Keep a second server ready.
    pub standby: bool,
    pub run_dir: PathBuf,
}

impl Config {
    pub fn from_env() -> Result<Self, String> {
        let servers: Vec<String> =
            need("REGRAFT_SERVERS")?.split(',').map(|s| s.trim().to_owned()).filter(|s| !s.is_empty()).collect();
        if servers.is_empty() {
            return Err("REGRAFT_SERVERS is empty".into());
        }
        let limit_mib = number("REGRAFT_LOG_LIMIT_MIB", 64)?;
        if limit_mib == 0 || limit_mib > 1 << 20 {
            return Err("REGRAFT_LOG_LIMIT_MIB is out of range".into());
        }
        let log_on = match get("REGRAFT_LOG").as_deref() {
            None | Some("on") => true,
            Some("off") => false,
            Some(_) => return Err("REGRAFT_LOG must be on or off".into()),
        };
        Ok(Self {
            servers,
            tls: Tls::read(&need("REGRAFT_CA_FILE")?)?,
            secret: read_secret(&need("REGRAFT_SECRET_FILE")?)?,
            log_limit: (limit_mib as usize) << 20,
            log_on,
            checkpoint_age: match number("REGRAFT_CHECKPOINT_SECS", 30)? {
                0 => None,
                n => Some(Duration::from_secs(n)),
            },
            standby: match get("REGRAFT_STANDBY").as_deref() {
                None | Some("off") => false,
                Some("on") => true,
                Some(_) => return Err("REGRAFT_STANDBY must be on or off".into()),
            },
            run_dir: get("REGRAFT_RUN_DIR").unwrap_or_else(|| "/run/regraft".into()).into(),
        })
    }
}

fn get(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

fn need(name: &str) -> Result<String, String> {
    get(name).ok_or_else(|| format!("{name} is not set"))
}

fn number(name: &str, default: u64) -> Result<u64, String> {
    match get(name) {
        None => Ok(default),
        Some(v) => v.trim().parse().map_err(|_| format!("{name} is not a whole number")),
    }
}

/// Which CA may sign for which server. Every GPU server has a CA of its own and the same name in its certificate, so
/// without this any one of them, or whoever rented its computer out, could answer at the address of another.
pub struct Tls {
    /// Trusts every CA in the file. For a server that the file does not name.
    any: Arc<rustls::ClientConfig>,
    /// Trusts only the certificates that follow a line `# server HOST:PORT`.
    named: HashMap<String, Arc<rustls::ClientConfig>>,
}

impl Tls {
    fn read(ca_file: &str) -> Result<Self, String> {
        let text = std::fs::read_to_string(ca_file).map_err(|e| format!("cannot use the CA file {ca_file}: {e}"))?;
        Self::parse(&text).map_err(|e| format!("cannot use the CA file {ca_file}: {e}"))
    }

    fn parse(text: &str) -> Result<Self, String> {
        let (mut all, mut by_name) = (Vec::new(), HashMap::<String, Vec<_>>::new());
        // A name counts for the next certificate only, so that one without a name never joins the server before it.
        let (mut name, mut pem) = (None, String::new());
        for line in text.lines() {
            if let Some(server) = line.strip_prefix("# server ") {
                name = Some(server.trim().to_owned());
            }
            pem.push_str(line);
            pem.push('\n');
            if line.trim_end() == "-----END CERTIFICATE-----" {
                let cert = CertificateDer::from_pem_slice(pem.as_bytes()).map_err(|e| e.to_string())?;
                if let Some(name) = name.take() {
                    by_name.entry(name).or_default().push(cert.clone());
                }
                all.push(cert);
                pem.clear();
            }
        }
        if all.is_empty() {
            return Err("it holds no certificate".into());
        }
        let named =
            by_name.into_iter().map(|(name, certs)| Ok((name, trust(certs)?))).collect::<Result<_, String>>()?;
        Ok(Self { any: trust(all)?, named })
    }

    /// The settings for a connection to this `HOST:PORT`.
    pub fn of(&self, server: &str) -> &Arc<rustls::ClientConfig> {
        self.named.get(server).unwrap_or(&self.any)
    }

    #[cfg(test)]
    pub fn for_test(any: rustls::ClientConfig) -> Self {
        Self { any: Arc::new(any), named: HashMap::new() }
    }
}

fn trust(certs: Vec<CertificateDer<'static>>) -> Result<Arc<rustls::ClientConfig>, String> {
    let mut roots = rustls::RootCertStore::empty();
    for cert in certs {
        roots.add(cert).map_err(|e| e.to_string())?;
    }
    // Deprecated for its lack of post-quantum key exchange. The other provider keeps a random generator
    // in the process, which copies of this machine would share (PROTOCOL.md section 1).
    #[allow(deprecated)]
    let provider = rustls::crypto::ring::default_provider();
    let mut config = rustls::ClientConfig::builder_with_provider(Arc::new(provider))
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| e.to_string())?
        .with_root_certificates(roots)
        .with_no_client_auth();
    // Forked machines must not share a ticket.
    config.resumption = rustls::client::Resumption::disabled();
    Ok(Arc::new(config))
}

/// Refuses a file that others can read, or that the group can change, like the server. The group may read it, so that
/// root can own the file while the program runs as another user. Errors never quote the file's contents.
fn read_secret(path: &str) -> Result<Zeroizing<[u8; 32]>, String> {
    let bad = |e| format!("cannot read the secret file {path}: {e}");
    // The mode is that of the file that is read, even if another one takes its place now.
    let mut file = std::fs::File::open(path).map_err(bad)?;
    let mode = file.metadata().map_err(bad)?.permissions().mode();
    if mode & 0o027 != 0 {
        return Err(format!("{path} is open to other users (mode {:o}). Run: chmod 600", mode & 0o777));
    }
    if mode & 0o040 != 0 {
        crate::say(&format!("warning: the group of {path} can read the secret in it. Run: chmod 600"));
    }
    let mut text = Zeroizing::new(String::new());
    file.read_to_string(&mut text).map_err(bad)?;
    let digits: Option<Vec<u8>> = text.trim().chars().map(|c| c.to_digit(16).map(|d| d as u8)).collect();
    let digits = digits
        .map(Zeroizing::new)
        .filter(|d| d.len() == 64)
        .ok_or_else(|| format!("{path} does not hold 64 hex digits"))?;
    Ok(Zeroizing::new(std::array::from_fn(|i| digits[2 * i] << 4 | digits[2 * i + 1])))
}

/// Writes `REGRAFT_STATS`. A failed write never disturbs the program. Clones write to the same file.
#[derive(Clone)]
pub struct Stats(Option<Arc<std::fs::File>>);

pub enum Value<'a> {
    Int(u64),
    Text(&'a str),
}

impl Stats {
    pub fn open() -> Self {
        Self(get("REGRAFT_STATS").and_then(|path| {
            let file = std::fs::OpenOptions::new().create(true).append(true).open(&path);
            file.map_err(|e| crate::say(&format!("cannot write REGRAFT_STATS to {path}: {e}"))).ok().map(Arc::new)
        }))
    }

    pub fn event(&self, name: &str, fields: &[(&str, Value)]) {
        let Some(file) = &self.0 else { return };
        let mut line = format!("{{\"event\":\"{name}\",\"t_ms\":{}", monotonic_ms());
        for (key, value) in fields {
            let _ = match value {
                Value::Int(n) => write!(line, ",\"{key}\":{n}"),
                Value::Text(s) => write!(line, ",\"{key}\":\"{}\"", escape(s)),
            };
        }
        line.push_str("}\n");
        let _ = file.as_ref().write_all(line.as_bytes());
    }
}

fn escape(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        match c {
            '"' | '\\' => out.extend(['\\', c]),
            c if c.is_control() => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

fn monotonic_ms() -> u64 {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `t` is a valid place for the result.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) };
    t.tv_sec as u64 * 1000 + t.tv_nsec as u64 / 1_000_000
}

#[cfg(test)]
mod tests {
    use super::*;

    const CERT: &str = "-----BEGIN CERTIFICATE-----\n\
        MIIBeDCCAR+gAwIBAgIUS+3iy2R593Bg2YGfcc64SLdkd+QwCgYIKoZIzj0EAwIw\n\
        ETEPMA0GA1UEAwwGdGVzdCBBMCAXDTI3MDEwMjIwMjAzNloYDzIxMjYxMjA5MjAy\n\
        MDM2WjARMQ8wDQYDVQQDDAZ0ZXN0IEEwWTATBgcqhkjOPQIBBggqhkjOPQMBBwNC\n\
        AAREoDkYrMKLaTvcIwbBHSGhwLr9k5/p4rm475LbZy+sM+iUsG/E9yRQNZBQ8zmW\n\
        NqYpui4MZI2qvJWeSjObihQ+o1MwUTAdBgNVHQ4EFgQUkCATQ30XUM4mC3cgkcp8\n\
        lKmJAyIwHwYDVR0jBBgwFoAUkCATQ30XUM4mC3cgkcp8lKmJAyIwDwYDVR0TAQH/\n\
        BAUwAwEB/zAKBggqhkjOPQQDAgNHADBEAiB9ORgEQs2o86AjagI9Po5RVQLX6mh9\n\
        Nj3AsGnS4kQxuAIgX81IyERCFldbQRaKRCizmv6nX0FED0IcVSj05+2+314=\n\
        -----END CERTIFICATE-----\n";

    #[test]
    fn a_ca_with_a_name_counts_only_for_that_server() {
        let tls = Tls::parse(&format!("# server a:1\n{CERT}{CERT}# server b:2\n{CERT}")).unwrap();
        assert_eq!(tls.named.len(), 2);
        assert!(!Arc::ptr_eq(tls.of("a:1"), &tls.any) && !Arc::ptr_eq(tls.of("a:1"), tls.of("b:2")));
        assert!(Arc::ptr_eq(tls.of("c:3"), &tls.any));
        // Files from before have no names.
        assert!(Tls::parse(CERT).unwrap().named.is_empty());
        assert!(Tls::parse("# server a:1\n").is_err());
    }

    #[test]
    fn a_secret_open_to_others_is_refused() {
        let path = std::env::temp_dir().join(format!("regraft-shim-{}-secret", std::process::id()));
        std::fs::write(&path, "ab".repeat(32)).unwrap();
        for (mode, fine) in
            [(0o600, true), (0o400, true), (0o640, true), (0o644, false), (0o660, false), (0o604, false)]
        {
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
            match read_secret(path.to_str().unwrap()) {
                Ok(secret) => assert!(fine && *secret == [0xab; 32], "mode {mode:o}"),
                Err(why) => assert!(!fine && why.contains("open to other users"), "mode {mode:o}: {why}"),
            }
        }
        std::fs::remove_file(&path).unwrap();
    }

    /// Two files keep changing places at one path: a good one, and one that others can read.
    #[test]
    fn a_file_swapped_after_the_check_is_not_read() {
        let at = |name| std::env::temp_dir().join(format!("regraft-shim-{}-{name}", std::process::id()));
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
            let found = (0..100_000).any(|_| read_secret(path.to_str().unwrap()).is_ok_and(|s| *s == [0xbb; 32]));
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            found
        });
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_file(&spare).unwrap();
        assert!(!read_open_file, "read a file that others can read");
    }
}
