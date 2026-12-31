//! Tells every shim in the machine about a hook. See PROTOCOL.md section 9.

use std::io::ErrorKind;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;
use tokio::task::JoinSet;

/// A shim answers within 4 s, and Virtax waits 5 s for this service.
pub const WAIT: Duration = Duration::from_millis(4500);

/// What happened to one hook.
#[derive(Debug, Default, PartialEq)]
pub struct Outcome {
    /// Shims that answered `ok`.
    pub answered: usize,
    /// One line for each shim that did not.
    pub failed: Vec<String>,
}

/// Send `line` to every shim at once, and wait for each to answer `ok`.
pub async fn tell(run_dir: &Path, line: &'static str, wait: Duration) -> std::io::Result<Outcome> {
    let mut asked = JoinSet::new();
    for (path, owner) in sockets(run_dir)? {
        asked.spawn(async move {
            let answer = tokio::time::timeout(wait, ask(&path, owner, line)).await;
            let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
            match answer {
                Ok(Ok(answered)) => Ok(answered),
                Ok(Err(e)) => Err(format!("{name}: {e}")),
                Err(_) => Err(format!("{name}: no answer in {} ms", wait.as_millis())),
            }
        });
    }
    let mut outcome = Outcome::default();
    for answer in asked.join_all().await {
        match answer {
            Ok(answered) => outcome.answered += answered as usize,
            Err(why) => outcome.failed.push(why),
        }
    }
    outcome.failed.sort();
    Ok(outcome)
}

/// Every socket with its owner. Any user can write to this folder, so links to other sockets are left out.
fn sockets(run_dir: &Path) -> std::io::Result<Vec<(PathBuf, u32)>> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(run_dir)? {
        let path = entry?.path();
        if path.extension().is_none_or(|e| e != "sock") {
            continue;
        }
        // This does not follow links. A file that is gone by now belonged to a shim that has ended.
        if let Ok(file) = std::fs::symlink_metadata(&path) {
            if file.file_type().is_socket() {
                found.push((path, file.uid()));
            }
        }
    }
    Ok(found)
}

/// False if the socket was left behind by a process that has ended, or was swapped for a link to another user's.
async fn ask(path: &Path, owner: u32, line: &str) -> std::io::Result<bool> {
    let mut stream = match UnixStream::connect(path).await {
        Ok(stream) => stream,
        Err(e) if matches!(e.kind(), ErrorKind::ConnectionRefused | ErrorKind::NotFound) => return Ok(false),
        Err(e) => return Err(e),
    };
    if stream.peer_cred()?.uid() != owner {
        return Ok(false);
    }
    stream.write_all(format!("{line}\n").as_bytes()).await?;
    let mut answer = [0; 3];
    stream.read_exact(&mut answer).await?;
    match &answer {
        b"ok\n" => Ok(true),
        _ => Err(std::io::Error::other("the answer was not ok")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::net::UnixListener;
    use std::time::Instant;

    struct Dir(PathBuf);

    impl Dir {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("regraft-guest-{}-{name}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
        /// A shim that waits, sends `answer` and returns the line it was told.
        fn shim(&self, pid: u32, delay: Duration, answer: &'static str) -> std::thread::JoinHandle<String> {
            let listener = UnixListener::bind(self.0.join(format!("{pid}.sock"))).unwrap();
            std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let mut line = String::new();
                BufReader::new(&stream).read_line(&mut line).unwrap();
                std::thread::sleep(delay);
                let _ = stream.write_all(answer.as_bytes());
                line
            })
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const NOW: Duration = Duration::ZERO;

    #[tokio::test]
    async fn tells_all_shims_at_once_and_skips_dead_ones() {
        let dir = Dir::new("all");
        let slow = Duration::from_millis(400);
        let shims = [dir.shim(1, slow, "ok\n"), dir.shim(2, slow, "ok\n"), dir.shim(3, slow, "ok\n")];
        drop(UnixListener::bind(dir.0.join("4.sock")).unwrap());
        std::fs::write(dir.0.join("guest.log"), "").unwrap();

        let start = Instant::now();
        let outcome = tell(&dir.0, "after-wake", WAIT).await.unwrap();
        assert!(start.elapsed() < 2 * slow, "asked one after the other");
        assert_eq!(outcome, Outcome { answered: 3, failed: vec![] });
        for shim in shims {
            assert_eq!(shim.join().unwrap(), "after-wake\n");
        }
    }

    #[tokio::test]
    async fn reports_shims_that_fail() {
        let dir = Dir::new("fail");
        dir.shim(1, NOW, "ok\n");
        dir.shim(2, NOW, "no\n");
        dir.shim(3, NOW, "");
        dir.shim(4, Duration::from_secs(1), "ok\n");
        let outcome = tell(&dir.0, "before-capture", Duration::from_millis(200)).await.unwrap();
        assert_eq!(outcome.answered, 1);
        assert_eq!(outcome.failed.len(), 3);
        assert_eq!(outcome.failed[0], "2.sock: the answer was not ok");
        assert_eq!(outcome.failed[2], "4.sock: no answer in 200 ms");
    }

    #[tokio::test]
    async fn never_follows_a_link() {
        let (dir, other) = (Dir::new("link"), Dir::new("link-target"));
        let target = other.0.join("1.sock");
        let listener = UnixListener::bind(&target).unwrap();
        listener.set_nonblocking(true).unwrap();
        std::os::unix::fs::symlink(&target, dir.0.join("1.sock")).unwrap();
        std::fs::write(dir.0.join("2.sock"), "").unwrap();
        assert_eq!(tell(&dir.0, "after-wake", WAIT).await.unwrap(), Outcome::default());
        assert_eq!(listener.accept().unwrap_err().kind(), ErrorKind::WouldBlock);
    }

    #[tokio::test]
    async fn no_shims_is_not_a_failure() {
        let dir = Dir::new("none");
        assert_eq!(tell(&dir.0, "after-wake", WAIT).await.unwrap(), Outcome::default());
    }
}
