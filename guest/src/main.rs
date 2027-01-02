//! Passes Virtax's hooks to every shim in the machine. See PROTOCOL.md section 9.
//!
//! Virtax's init runs it as `regraft-guest [--run-dir DIR] SOCKET` and calls it over that socket. It answers
//! `before-capture` only once every shim has closed its connection.
//!
//! `regraft-guest move HOST:PORT` moves the programs in this machine to another GPU server while they run.

mod shims;
mod virtax;

use std::io::Write;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tonic::{Request, Response, Status};
use virtax::guest_server::{Guest, GuestServer};
use virtax::{ConfigureAnswer, ConfigureRequest, HookAnswer, HookRequest, Moment};

/// Shims of other users that one line of the log names. They choose the names, and the log is never emptied.
const MAX_NAMED: usize = 8;

struct Service {
    run_dir: PathBuf,
}

impl Service {
    /// One line on stderr and in `guest.log`. A failed write never stops a hook.
    fn log(&self, line: &str) {
        let t = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or(Duration::ZERO);
        // Names in it come from outside, and must not look like more lines.
        let line = line.replace(char::is_control, " ");
        let line = format!("{}.{:03} regraft-guest: {line}\n", t.as_secs(), t.subsec_millis());
        let _ = std::io::stderr().write_all(line.as_bytes());
        let _ = open_log(&self.run_dir).and_then(|mut f| f.write_all(line.as_bytes()));
    }
}

#[tonic::async_trait]
impl Guest for Service {
    async fn configure(&self, request: Request<ConfigureRequest>) -> Result<Response<ConfigureAnswer>, Status> {
        let request = request.into_inner();
        if !matches!(request.config.trim(), "" | "{}" | "null") {
            self.log("refused a config, because this service takes none");
            return Err(Status::invalid_argument("regraft-guest takes no config"));
        }
        self.log(&format!("ready in machine {}", request.machine));
        Ok(Response::new(ConfigureAnswer { configured: true }))
    }

    async fn hook(&self, request: Request<HookRequest>) -> Result<Response<HookAnswer>, Status> {
        let moment = Moment::try_from(request.into_inner().moment)
            .map_err(|e| Status::unimplemented(format!("unknown hook: {e}")))?;
        let line = moment.line();
        let start = Instant::now();
        let outcome = shims::tell(&self.run_dir, line, shims::WAIT)
            .await
            .map_err(|e| Status::internal(format!("cannot read {}: {e}", self.run_dir.display())));
        if let Ok(o) = &outcome {
            if !o.ignored.is_empty() {
                self.log(&format!("hook {line}: went on without {}", first_few(&o.ignored)));
            }
        }
        let result = outcome.and_then(|o| match o.failed.is_empty() {
            true => Ok(o.answered),
            false => Err(Status::deadline_exceeded(format!("{} answered, {}", o.answered, o.failed.join(", ")))),
        });
        let ms = start.elapsed().as_millis();
        match result {
            Ok(n) => {
                self.log(&format!("hook {line}: {n} shims answered in {ms} ms"));
                Ok(Response::new(HookAnswer { done: true }))
            }
            Err(e) => {
                self.log(&format!("hook {line} FAILED after {ms} ms: {}", e.message()));
                Err(e)
            }
        }
    }
}

fn first_few(names: &[String]) -> String {
    match names.len().saturating_sub(MAX_NAMED) {
        0 => names.join(", "),
        more => format!("{}, and {more} more", names[..MAX_NAMED].join(", ")),
    }
}

fn open_log(run_dir: &Path) -> std::io::Result<std::fs::File> {
    let mut options = std::fs::OpenOptions::new();
    options.create(true).append(true).mode(0o644).custom_flags(libc::O_NOFOLLOW).open(run_dir.join("guest.log"))
}

/// Programs that do not run as root put their sockets here too.
fn make_run_dir(dir: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    // While only root can write here, so that nobody else can own the log. The sticky bit then protects it.
    let _ = open_log(dir);
    std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o1777))
}

/// Virtax's init runs as root, and nobody else may call hooks. The socket gets its mode before it gets its file, which
/// Linux then makes with that mode. A `chmod` after `bind` would leave a moment to connect in between.
fn bind_private(path: &str) -> std::io::Result<tokio::net::UnixListener> {
    let socket = tokio::net::UnixSocket::new_stream()?;
    // SAFETY: the socket is open.
    if unsafe { libc::fchmod(socket.as_raw_fd(), 0o600) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    socket.bind(path)?;
    socket.listen(1024)
}

fn run() -> Result<(), String> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut run_dir = PathBuf::from("/run/regraft");
    if args.len() >= 3 && args[0] == "--run-dir" {
        run_dir = args.remove(1).into();
        args.remove(0);
    }
    if let [order, server] = args.as_slice() {
        if order == "move" {
            let runtime =
                tokio::runtime::Builder::new_current_thread().enable_all().build().map_err(|e| e.to_string())?;
            let moved = runtime.block_on(shims::move_all(&run_dir, server));
            return match moved.map_err(|e| format!("cannot read {}: {e}", run_dir.display()))? {
                true => Ok(()),
                false => Err("not every program moved".into()),
            };
        }
    }
    let [socket] = args.as_slice() else {
        return Err(
            "usage: regraft-guest [--run-dir DIR] SOCKET\n       regraft-guest [--run-dir DIR] move HOST:PORT".into()
        );
    };
    make_run_dir(&run_dir).map_err(|e| format!("cannot use {}: {e}", run_dir.display()))?;

    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().map_err(|e| e.to_string())?;
    runtime.block_on(async {
        // Virtax starts this service again if it ends, and the old socket file is still there then.
        let _ = std::fs::remove_file(socket);
        let listener = bind_private(socket).map_err(|e| format!("cannot listen on {socket}: {e}"))?;
        tonic::transport::Server::builder()
            .add_service(GuestServer::new(Service { run_dir }))
            .serve_with_incoming(tokio_stream::wrappers::UnixListenerStream::new(listener))
            .await
            .map_err(|e| e.to_string())
    })
}

fn main() {
    if let Err(why) = run() {
        eprintln!("regraft-guest: {why}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_log_names_only_a_few_shims() {
        let names: Vec<String> = (0..70).map(|i| i.to_string()).collect();
        assert_eq!(first_few(&names[..2]), "0, 1");
        assert_eq!(first_few(&names[..8]), "0, 1, 2, 3, 4, 5, 6, 7");
        assert_eq!(first_few(&names), "0, 1, 2, 3, 4, 5, 6, 7, and 62 more");
    }

    #[tokio::test]
    async fn the_control_socket_is_never_open_to_others() {
        let path = std::env::temp_dir().join(format!("regraft-guest-{}-private.sock", std::process::id()));
        // SAFETY: this call only swaps a number.
        let old = unsafe { libc::umask(0) };
        let listener = bind_private(path.to_str().unwrap());
        // SAFETY: as above.
        unsafe { libc::umask(old) };
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        std::fs::remove_file(&path).unwrap();
        listener.unwrap();
        assert_eq!(mode & 0o777, 0o600);
    }
}
