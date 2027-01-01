//! What the server prints for people, on stderr.

use std::io::Write;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// One line on stderr. Unlike `eprintln!`, it does not panic when the log cannot be written, such as on a full disk.
pub fn say(line: &str) {
    let _ = std::io::stderr().write_all(format!("{line}\n").as_bytes());
}

/// Lines about connections that have not shown a secret. Anyone can cause as many as they like, so only the first few
/// of each minute are printed, whatever address they come from. The rest are counted.
#[derive(Default)]
pub struct StrangerLog(Mutex<Minute>);

const LINES_A_MINUTE: u32 = 10;

#[derive(Default)]
struct Minute {
    began: Option<Instant>,
    printed: u32,
    left_out: u64,
}

impl StrangerLog {
    pub fn say(&self, line: &str) {
        let line = self.0.lock().unwrap_or_else(|e| e.into_inner()).next(line, Instant::now());
        if let Some(line) = line {
            say(&line);
        }
    }
}

impl Minute {
    /// What to print for this line, if anything.
    fn next(&mut self, line: &str, now: Instant) -> Option<String> {
        let mut note = String::new();
        if self.began.is_none_or(|began| now.duration_since(began) >= Duration::from_secs(60)) {
            if self.left_out > 0 {
                note = format!(" ({} such lines were left out before this one)", self.left_out);
            }
            *self = Self { began: Some(now), printed: 0, left_out: 0 };
        }
        if self.printed == LINES_A_MINUTE {
            self.left_out += 1;
            return None;
        }
        self.printed += 1;
        if self.printed == LINES_A_MINUTE {
            note = " (more in this minute are only counted)".into();
        }
        Some(format!("{line}{note}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strangers_cannot_fill_the_log() {
        let (mut minute, start) = (Minute::default(), Instant::now());
        let mut printed = |from: u64, count: u64| -> Vec<String> {
            (0..count).filter_map(|i| minute.next("x", start + Duration::from_millis(from + i))).collect()
        };
        assert_eq!(printed(0, 3), ["x"; 3]);
        let rest = printed(1000, 5000);
        assert_eq!(rest.len(), 7);
        assert_eq!(rest[6], "x (more in this minute are only counted)");
        let next = printed(60_000, 5000);
        assert_eq!(next.len(), 10);
        assert_eq!(next[0], "x (4993 such lines were left out before this one)");
        assert_eq!(next[1], "x");
    }
}
