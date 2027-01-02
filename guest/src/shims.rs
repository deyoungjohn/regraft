//! Tells every shim in the machine about a hook. See PROTOCOL.md section 9.

use std::collections::HashMap;
use std::fs::{Metadata, OpenOptions};
use std::io::ErrorKind;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;
use tokio::task::JoinSet;
use tokio::time::{timeout_at, Instant};

/// A shim answers within 4 s, and Virtax waits 5 s for this service.
pub const WAIT: Duration = Duration::from_millis(4500);
/// The same for shims of other users. Root's shims start their 2 s hold when they answer, and Virtax captures the machine
/// only after the last answer, so a socket that never answers must not use up that time.
const WAIT_FOR_OTHERS: Duration = Duration::from_secs(1);
/// Sockets asked for one user, so that nobody can use up this service's open files. Root has no limit.
const MAX_PER_USER: usize = 64;
/// The same for all other users together, because one person may have many user IDs, such as those in /etc/subuid. Each
/// socket takes up to two open files, and a process usually may have 1,024.
const MAX_OF_OTHERS: usize = 256;

/// What happened to one hook.
#[derive(Debug, Default, PartialEq)]
pub struct Outcome {
    /// Shims that answered `ok`.
    pub answered: usize,
    /// One line for each shim of root, or of the user this service runs as, that did not.
    pub failed: Vec<String>,
    /// The same for other users. Those are only logged, or any user could stop the machine's points. A real shim that
    /// missed a hook still never shares its connection with a copy (PROTOCOL.md section 9).
    pub ignored: Vec<String>,
}

/// Send `line` to every shim at once, and wait for each to answer `ok`. `wait` includes the time to read the folder.
pub async fn tell(run_dir: &Path, line: &'static str, wait: Duration) -> std::io::Result<Outcome> {
    // SAFETY: this call only returns a number.
    let me = unsafe { libc::geteuid() };
    let trusted = |owner: u32| owner == 0 || owner == me;
    let start = Instant::now();
    let mut outcome = Outcome::default();
    let mut asked = JoinSet::new();
    let (found, left_out) = sockets(run_dir, trusted)?;
    for (path, owner) in found {
        let wait = if trusted(owner) { wait } else { wait.min(WAIT_FOR_OTHERS) };
        asked.spawn(async move {
            let answer = timeout_at(start + wait, ask(&path, owner, line)).await;
            let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
            let answer = match answer {
                Ok(Ok(answered)) => Ok(answered),
                Ok(Err(e)) => Err(format!("{name}: {e}")),
                Err(_) => Err(format!("{name}: no answer in {} ms", wait.as_millis())),
            };
            (owner, answer)
        });
    }
    for (owner, answer) in asked.join_all().await {
        match answer {
            Ok(answered) => outcome.answered += answered as usize,
            Err(why) if trusted(owner) => outcome.failed.push(why),
            Err(why) => outcome.ignored.push(format!("{why} (user {owner})")),
        }
    }
    for (owner, count) in left_out {
        outcome.ignored.push(format!("{count} more sockets of user {owner} were not asked"));
    }
    outcome.failed.sort();
    outcome.ignored.sort();
    Ok(outcome)
}

type Found = (Vec<(PathBuf, u32)>, HashMap<u32, usize>);

/// Every socket with its owner, and how many were left out because of `MAX_PER_USER` and `MAX_OF_OTHERS`. Any user can write to
/// this folder, so links to other sockets are left out too.
fn sockets(run_dir: &Path, trusted: impl Fn(u32) -> bool) -> std::io::Result<Found> {
    let (mut found, mut per_user, mut left_out) = (Vec::new(), HashMap::new(), HashMap::new());
    let mut others = 0;
    for entry in std::fs::read_dir(run_dir)? {
        let path = entry?.path();
        if path.extension().is_none_or(|e| e != "sock") {
            continue;
        }
        // This does not follow links. A file that is gone by now belonged to a shim that has ended.
        if let Ok(file) = std::fs::symlink_metadata(&path) {
            let owner = file.uid();
            if !is_own_socket(&file, owner) {
                continue;
            }
            let count = per_user.entry(owner).or_insert(0);
            *count += 1;
            if trusted(owner) {
                found.push((path, owner));
            } else if *count <= MAX_PER_USER && others < MAX_OF_OTHERS {
                others += 1;
                found.push((path, owner));
            } else {
                *left_out.entry(owner).or_insert(0) += 1;
            }
        }
    }
    // Root's shims first, so that they get their open files before any other.
    found.sort_by_key(|(_, owner)| !trusted(*owner));
    Ok((found, left_out))
}

/// Whether this is a socket of `owner` and not a link. A second link means that it may be another user's socket, linked
/// here.
fn is_own_socket(file: &Metadata, owner: u32) -> bool {
    file.file_type().is_socket() && file.nlink() == 1 && file.uid() == owner
}

/// False if the socket was left behind by a process that has ended, or was swapped for another file.
async fn ask(path: &Path, owner: u32, line: &str) -> std::io::Result<bool> {
    let Some(mut stream) = connect(path, owner).await? else { return Ok(false) };
    stream.write_all(format!("{line}\n").as_bytes()).await?;
    let mut answer = [0; 3];
    stream.read_exact(&mut answer).await?;
    match &answer {
        b"ok\n" => Ok(true),
        _ => Err(std::io::Error::other("the answer was not ok")),
    }
}

/// Connect to a shim's socket, if it is still one.
async fn connect(path: &Path, owner: u32) -> std::io::Result<Option<UnixStream>> {
    // Its owner can swap the file at any moment, so what is checked here is also what the connection goes to.
    let file = match OpenOptions::new().read(true).custom_flags(libc::O_PATH | libc::O_NOFOLLOW).open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    if !is_own_socket(&file.metadata()?, owner) {
        return Ok(None);
    }
    let stream = match UnixStream::connect(format!("/proc/self/fd/{}", file.as_raw_fd())).await {
        Ok(stream) => stream,
        Err(e) if e.kind() == ErrorKind::ConnectionRefused => return Ok(None),
        Err(e) => return Err(e),
    };
    drop(file);
    Ok((stream.peer_cred()?.uid() == owner).then_some(stream))
}

/// Move every program of root, or of this user, to another GPU server, and say how it went. False unless all moved.
pub async fn move_all(run_dir: &Path, server: &str) -> std::io::Result<bool> {
    // SAFETY: this call only returns a number.
    let me = unsafe { libc::geteuid() };
    let trusted = |owner: u32| owner == 0 || owner == me;
    let mut asked = JoinSet::new();
    for (path, owner) in sockets(run_dir, trusted)?.0.into_iter().filter(|(_, owner)| trusted(*owner)) {
        let order = format!("move {server}");
        asked.spawn(async move {
            let name = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
            let mut answer = question(&path, owner, &order).await;
            while matches!(&answer, Ok(Some(text)) if text == "ok" || text.starts_with("moving ")) {
                tokio::time::sleep(Duration::from_millis(100)).await;
                answer = question(&path, owner, "move-status").await;
            }
            (name, answer)
        });
    }
    let (mut moved, mut failed) = (0, 0);
    while let Some(result) = asked.join_next().await {
        let (name, answer) = result.map_err(std::io::Error::other)?;
        let text = match answer {
            Ok(None) => continue,
            Ok(Some(text)) => text.replace(char::is_control, " "),
            Err(e) => format!("failed: {e}"),
        };
        let done = text.starts_with("moved ");
        (moved, failed) = (moved + done as usize, failed + !done as usize);
        println!("program {name}: {text}");
    }
    if moved + failed == 0 {
        println!("no program uses Regraft here");
    }
    Ok(moved > 0 && failed == 0)
}

/// One line for a shim, and its answer. `None` if the program has ended.
async fn question(path: &Path, owner: u32, line: &str) -> std::io::Result<Option<String>> {
    let Some(mut stream) = connect(path, owner).await? else { return Ok(None) };
    stream.write_all(format!("{line}\n").as_bytes()).await?;
    let (mut stream, mut answer) = (stream.take(4096), String::new());
    timeout_at(Instant::now() + WAIT, stream.read_to_string(&mut answer)).await.map_err(std::io::Error::other)??;
    match answer.trim_end() {
        "" => Err(std::io::Error::other("no answer, so its shim may be too old to move")),
        text => Ok(Some(text.into())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Write};
    use std::os::unix::net::UnixListener;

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
        assert_eq!(outcome, Outcome { answered: 3, ..Outcome::default() });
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
        std::fs::hard_link(&target, dir.0.join("3.sock")).unwrap();
        assert_eq!(tell(&dir.0, "after-wake", WAIT).await.unwrap(), Outcome::default());
        // Nor if the file is swapped after the folder is read.
        let owner = std::fs::metadata(&target).unwrap().uid();
        for swapped in ["1.sock", "2.sock", "3.sock", "4.sock"] {
            let path = dir.0.join(swapped);
            let answer = tokio::time::timeout(Duration::from_secs(1), ask(&path, owner, "after-wake")).await;
            assert!(!answer.expect("it waits for an answer from the link's target").unwrap(), "{swapped}");
        }
        assert_eq!(listener.accept().unwrap_err().kind(), ErrorKind::WouldBlock);
    }

    #[tokio::test]
    async fn other_users_cannot_fail_a_hook() {
        // SAFETY: this call only returns a number.
        if unsafe { libc::geteuid() } != 0 {
            eprintln!("skipped: only root can start a process of another user");
            return;
        }
        let dir = Dir::new("users");
        std::fs::set_permissions(&dir.0, std::os::unix::fs::PermissionsExt::from_mode(0o1777)).unwrap();
        // 70 sockets that accept and never answer, made by the user `nobody`.
        let make = "import socket, sys, time\nheld = []\nfor i in range(70):\n    s = socket.socket(socket.AF_UNIX)\n    \
                    s.bind(f'{sys.argv[1]}/{i + 100}.sock'); s.listen(); held.append(s)\nprint(flush=True)\ntime.sleep(60)";
        let mut other = std::process::Command::new("setpriv")
            .args(["--reuid=65534", "--regid=65534", "--clear-groups", "python3", "-c", make])
            .arg(&dir.0)
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        BufReader::new(other.stdout.take().unwrap()).read_line(&mut String::new()).unwrap();
        dir.shim(1, NOW, "ok\n");
        let start = Instant::now();
        let outcome = tell(&dir.0, "before-capture", WAIT).await.unwrap();
        let took = start.elapsed();
        other.kill().unwrap();
        other.wait().unwrap();
        assert_eq!((outcome.answered, outcome.failed.len(), outcome.ignored.len()), (1, 0, 65));
        assert!(took < Duration::from_millis(1500), "root's shim waited {took:?} of its 2 s hold for another user");
    }

    #[test]
    fn many_users_together_get_a_limited_number_of_sockets() {
        // SAFETY: this call only returns a number.
        if unsafe { libc::geteuid() } != 0 {
            eprintln!("skipped: only root can make files of other users");
            return;
        }
        let dir = Dir::new("many-users");
        for user in 0..20 {
            for i in 0..MAX_PER_USER {
                let path = dir.0.join(format!("{user}x{i}.sock"));
                drop(UnixListener::bind(&path).unwrap());
                std::os::unix::fs::lchown(&path, Some(100_000 + user), None).unwrap();
            }
        }
        drop(UnixListener::bind(dir.0.join("1.sock")).unwrap());
        let (found, left_out) = sockets(&dir.0, |owner| owner == 0).unwrap();
        assert_eq!((found.len(), found[0].1), (MAX_OF_OTHERS + 1, 0));
        assert_eq!(left_out.values().sum::<usize>(), 20 * MAX_PER_USER - MAX_OF_OTHERS);
    }

    #[tokio::test]
    async fn no_shims_is_not_a_failure() {
        let dir = Dir::new("none");
        assert_eq!(tell(&dir.0, "after-wake", WAIT).await.unwrap(), Outcome::default());
    }
}
