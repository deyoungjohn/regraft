//! A second GPU server that follows the program, so that the program can change to it at any call.
//!
//! A thread restores the checkpoint there, and then repeats every call that the program makes. It compares each read with
//! what the program saw, and the whole used memory at each checkpoint. Nothing depends on it: whenever something is wrong
//! with the copy, the thread drops it, and a lost server means the usual rebuild. See PROTOCOL.md section 12.

use crate::config::{Config, Stats, Value};
use crate::connection::{Connection, Failure};
use crate::gate::{spawn, Gate};
use crate::log::Log;
use crate::session::{self, Identity, MAX_WAITING};
use regraft_proto::{Kernel, Message, ARENA_BASE};
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// How long to wait after a failure before the next try.
const PAUSE: Duration = Duration::from_secs(5);
/// Ask an idle server this often whether it is still there. This also takes in its `ALIVE` messages.
const PROBE: Duration = Duration::from_secs(2);
/// Rough memory cost of an item besides its frame.
const ITEM_COST: usize = 128;

/// One thing to repeat or to compare, in the program's order.
pub enum Item {
    Load(Program),
    Run(Vec<u8>),
    Read {
        addr: u64,
        len: u64,
        sha: [u8; 32],
    },
    /// The program's memory at a checkpoint.
    Compare {
        len: u64,
        sha: [u8; 32],
    },
}

impl Item {
    fn cost(&self) -> usize {
        ITEM_COST
            + match self {
                Item::Load(p) => p.frame.len(),
                Item::Run(frame) => frame.len(),
                _ => 0,
            }
    }
}

pub struct Program {
    pub id: u32,
    /// The whole `LOAD` request.
    pub frame: Vec<u8>,
    pub kernels: Vec<Kernel>,
}

/// What a copy starts from. The log since the checkpoint follows as items.
pub struct Start {
    pub programs: Vec<Program>,
    pub data: Arc<Vec<u8>>,
    pub sha: [u8; 32],
}

/// What the thread wants from the program's next call.
pub enum Wish {
    Nothing,
    Start,
    /// A move is ready: change servers now.
    Change,
}

#[derive(Clone, Copy, PartialEq)]
enum Phase {
    /// There is no copy.
    Off,
    /// Connected, and waiting for a `Start`.
    Waiting,
    Restoring,
    Following,
}

enum Handover {
    No,
    Asked,
    Done(Box<Result<Connection, String>>),
}

struct State {
    phase: Phase,
    /// The server that has the copy, or will.
    server: String,
    /// The program's own server and the epoch of that connection. Without one there is nothing to follow.
    main: Option<(String, u64)>,
    identity: Option<Identity>,
    servers: Vec<String>,
    /// Where the user wants the program to move.
    target: Option<String>,
    /// What to tell `move-status`.
    status: String,
    start: Option<Start>,
    items: VecDeque<Item>,
    bytes: usize,
    /// The copy has done everything at least once.
    near: bool,
    /// Why the program gave up on the copy.
    dropped: Option<&'static str>,
    handover: Handover,
    running: bool,
    closed: bool,
}

pub struct Mirror {
    config: Arc<Config>,
    stats: Stats,
    gate: Arc<Gate>,
    state: Mutex<State>,
    changed: Condvar,
}

impl Mirror {
    pub fn new(config: Arc<Config>, stats: Stats, gate: Arc<Gate>) -> Arc<Self> {
        let state = State {
            phase: Phase::Off,
            server: String::new(),
            main: None,
            identity: None,
            servers: config.servers.clone(),
            target: None,
            status: "none".into(),
            start: None,
            items: VecDeque::new(),
            bytes: 0,
            near: false,
            dropped: None,
            handover: Handover::No,
            running: false,
            closed: false,
        };
        Arc::new(Self { config, stats, gate, state: Mutex::new(state), changed: Condvar::new() })
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn wait<'a>(&self, state: MutexGuard<'a, State>, time: Duration) -> MutexGuard<'a, State> {
        self.changed.wait_timeout(state, time).unwrap_or_else(|e| e.into_inner()).0
    }

    // ---- For the hook thread ----

    /// Answer a line that is not a hook.
    pub fn order(self: &Arc<Self>, line: &str) -> Option<String> {
        if line == "move-status" {
            return Some(self.lock().status.clone());
        }
        let server = line.strip_prefix("move ")?.trim();
        let good = server.rsplit_once(':').is_some_and(|(host, port)| !host.is_empty() && port.parse::<u16>().is_ok());
        if !good || server.contains(|c: char| c.is_whitespace() || c.is_control() || c == ',') {
            return Some("failed: the server must be HOST:PORT".into());
        }
        if !self.config.log_on {
            return Some("failed: recovery is off".into());
        }
        let mut s = self.lock();
        if s.closed {
            return Some("failed: the program's session has ended".into());
        }
        if s.main.as_ref().is_some_and(|(name, _)| name == server) {
            s.target = None;
            s.status = format!("moved {server}");
        } else {
            s.target = Some(server.into());
            s.status = format!("moving {server}");
            self.start_thread(&mut s);
        }
        self.changed.notify_all();
        Some("ok".into())
    }

    fn start_thread(self: &Arc<Self>, s: &mut State) {
        if !s.running {
            let mirror = self.clone();
            match spawn("regraft-mirror", move || mirror.work()) {
                Ok(()) => s.running = true,
                Err(e) => crate::say(&format!("cannot start the thread for a second server: {e}")),
            }
        }
    }

    // ---- For the calling thread ----

    /// The program now uses this connection.
    pub fn set_main(self: &Arc<Self>, server: &str, epoch: u64, identity: &Option<Identity>) {
        let mut s = self.lock();
        s.main = Some((server.into(), epoch));
        s.identity.clone_from(identity);
        // A rebuild may have brought the program there already.
        if s.target.as_deref() == Some(server) {
            s.target = None;
            s.status = format!("moved {server}");
        }
        if !s.servers.iter().any(|name| name == server) {
            s.servers.push(server.into());
        }
        if self.config.standby && self.config.log_on {
            self.start_thread(&mut s);
        }
        self.changed.notify_all();
    }

    /// The program lost its server and no copy can replace it. Frees the other server's session too, because the
    /// rebuild may need it.
    pub fn clear_main(&self) {
        let mut s = self.lock();
        if s.main.take().is_some() && s.phase != Phase::Off {
            self.gate.cut();
        }
        self.changed.notify_all();
    }

    pub fn close(&self) {
        self.lock().closed = true;
        self.clear_main();
    }

    pub fn wish(&self) -> Wish {
        let s = self.lock();
        match s.phase {
            Phase::Waiting if s.start.is_none() => Wish::Start,
            Phase::Following if s.target.as_ref() == Some(&s.server) && (s.near || s.bytes > self.config.log_limit) => {
                Wish::Change
            }
            _ => Wish::Nothing,
        }
    }

    pub fn start(&self, start: Start, log: &Log) {
        let mut s = self.lock();
        if s.phase != Phase::Waiting {
            return;
        }
        s.items = log.items().collect();
        s.bytes = s.items.iter().map(Item::cost).sum();
        s.start = Some(start);
        s.phase = Phase::Restoring;
        self.changed.notify_all();
    }

    /// Add what the program just did. `item` runs only if there is a copy.
    pub fn push(&self, item: impl FnOnce() -> Item) {
        let mut s = self.lock();
        if !matches!(s.phase, Phase::Restoring | Phase::Following) || s.dropped.is_some() {
            return;
        }
        let item = item();
        s.bytes += item.cost();
        s.items.push_back(item);
        if s.bytes > 4 * self.config.log_limit {
            s.dropped = Some("it cannot keep up with the program");
            s.items = VecDeque::new();
            s.bytes = 0;
        }
        self.changed.notify_all();
    }

    /// Wait for the copy to do everything that is left, and take its connection. Also gives its server and how many items
    /// were left. `None` if there is no copy that follows the program.
    pub fn take(&self) -> Option<Result<(Connection, String, usize), String>> {
        let mut s = self.lock();
        if s.phase != Phase::Following || s.dropped.is_some() || !s.running {
            return None;
        }
        let left = s.items.len();
        s.handover = Handover::Asked;
        self.changed.notify_all();
        while matches!(s.handover, Handover::Asked) && s.running {
            s = self.wait(s, PROBE);
        }
        let name = s.server.clone();
        let result = match std::mem::replace(&mut s.handover, Handover::No) {
            Handover::Done(result) => *result,
            _ => Err("internal fault in the thread for the second server".into()),
        };
        Some(match result {
            Ok(c) if c.is_current() => {
                if s.target.as_ref() == Some(&name) {
                    s.target = None;
                    s.status = format!("moved {name}");
                }
                Ok((c, name, left))
            }
            Ok(_) => Err("closed by a hook".into()),
            Err(why) => Err(why),
        })
    }

    // ---- The thread ----

    fn work(&self) {
        let run = std::panic::AssertUnwindSafe(|| while self.one_copy() {});
        let _ = std::panic::catch_unwind(run);
        // Whoever waits for this thread must not wait for ever.
        let mut s = self.lock();
        s.running = false;
        s.phase = Phase::Off;
        self.changed.notify_all();
    }

    /// Make one copy and keep it until it is taken or lost. False once the session has ended.
    fn one_copy(&self) -> bool {
        let Some((server, epoch, identity)) = self.choose() else { return false };
        let result = self.follow(&server, epoch, identity);
        let mut s = self.lock();
        s.phase = Phase::Off;
        s.start = None;
        s.items = VecDeque::new();
        s.bytes = 0;
        s.near = false;
        s.dropped = None;
        let Err(why) = result else {
            self.changed.notify_all();
            return true;
        };
        if matches!(s.handover, Handover::Asked) {
            s.handover = Handover::Done(Box::new(Err(why.clone())));
        }
        // After a hook or the loss of the program's own server, a move starts again.
        let own_fault = s.main.as_ref().is_some_and(|(_, e)| *e == epoch) && self.gate.is_current(epoch);
        if own_fault && s.target.as_ref() == Some(&server) {
            s.target = None;
            s.status = format!("failed {server}: {}", why.replace(char::is_control, " "));
        }
        self.changed.notify_all();
        drop(s);
        self.stats.event("standby_lost", &[("server", Value::Text(&server)), ("reason", Value::Text(&why))]);
        let (start, mut s) = (Instant::now(), self.lock());
        while !s.closed && s.target.is_none() && start.elapsed() < PAUSE {
            s = self.wait(s, PAUSE.saturating_sub(start.elapsed()));
        }
        true
    }

    /// Wait until a copy is wanted and possible, and pick its server.
    fn choose(&self) -> Option<(String, u64, Option<Identity>)> {
        let mut s = self.lock();
        loop {
            if s.closed {
                return None;
            }
            if let Some((main, epoch)) = s.main.clone().filter(|(_, e)| self.gate.is_current(*e)) {
                let server = match &s.target {
                    Some(target) => Some(target.clone()),
                    None if self.config.standby => {
                        // The one after the last that was tried, which may have failed.
                        let count = s.servers.len();
                        let last = s.servers.iter().position(|name| *name == s.server).unwrap_or(0);
                        (1..=count).map(|i| &s.servers[(last + i) % count]).find(|name| **name != main).cloned()
                    }
                    None => None,
                };
                if let Some(server) = server {
                    s.server.clone_from(&server);
                    return Some((server, epoch, s.identity.clone()));
                }
            }
            s = self.wait(s, PROBE);
        }
    }

    /// Why this copy must end now, if it must.
    fn check(&self, s: &State, epoch: u64) -> Result<(), String> {
        if s.closed || s.main.as_ref().is_none_or(|(_, e)| *e != epoch) {
            return Err("the program lost its own server first".into());
        }
        if let Some(why) = s.dropped {
            return Err(why.into());
        }
        let wanted = s.target.as_ref().map_or(self.config.standby, |target| *target == s.server);
        wanted.then_some(()).ok_or_else(|| "another server was asked for".into())
    }

    fn follow(&self, server: &str, epoch: u64, identity: Option<Identity>) -> Result<(), String> {
        let begin = Instant::now();
        let mut c = Connection::open(server, &self.config.tls, &self.gate, epoch).map_err(text)?;
        session::greet(&mut c, &self.config, &identity).map_err(|e| e.to_string())?;

        let mut s = self.lock();
        s.phase = Phase::Waiting;
        let start = loop {
            self.check(&s, epoch)?;
            if let Some(start) = s.start.take() {
                break start;
            }
            let (now, waiting) = (Instant::now(), self.wait(s, PROBE));
            s = waiting;
            if s.start.is_none() && now.elapsed() >= PROBE {
                drop(s);
                c.sync().map_err(text)?;
                s = self.lock();
            }
        };
        drop(s);

        let Start { mut programs, data, sha } = start;
        let all = programs.iter_mut().map(|p| (p.id, &mut p.frame, &p.kernels));
        session::restore(&mut c, all, &data, &sha).map_err(|e| e.to_string())?;
        drop((programs, data));
        self.lock().phase = Phase::Following;

        let mut due = VecDeque::new();
        let (mut unproven, mut ready) = (false, false);
        loop {
            let mut s = self.lock();
            self.check(&s, epoch)?;
            if let Some(item) = s.items.pop_front() {
                s.bytes -= item.cost();
                drop(s);
                unproven = true;
                self.repeat(&mut c, item, &mut due)?;
            } else if unproven {
                drop(s);
                while compare_next(&mut c, &mut due)? {}
                c.sync().map_err(text)?;
                unproven = false;
                // The program may already have done more, but not much.
                self.lock().near = true;
                if !ready {
                    ready = true;
                    let ms = begin.elapsed().as_millis() as u64;
                    self.stats.event("standby_ready", &[("server", Value::Text(server)), ("ms", Value::Int(ms))]);
                }
            } else if matches!(s.handover, Handover::Asked) {
                s.handover = Handover::Done(Box::new(Ok(c)));
                // The program's next copy waits for `set_main`.
                s.main = None;
                s.phase = Phase::Off;
                return Ok(());
            } else {
                // An empty log also makes a copy that is ready.
                if !ready {
                    unproven = true;
                    continue;
                }
                let now = Instant::now();
                let s = self.wait(s, PROBE);
                let idle = s.items.is_empty() && now.elapsed() >= PROBE;
                drop(s);
                if idle {
                    c.sync().map_err(text)?;
                }
            }
        }
    }

    fn repeat(&self, c: &mut Connection, item: Item, due: &mut Due) -> Result<(), String> {
        let (addr, len, sha, what) = match item {
            Item::Run(mut frame) => return c.post(&mut frame).map_err(text),
            Item::Load(mut p) => {
                // The reply must be the next one.
                while compare_next(c, due)? {}
                let kernels = session::load(c, p.id, &mut p.frame).map_err(text)?;
                return (kernels == p.kernels).then_some(()).ok_or_else(|| "a module has other kernels there".into());
            }
            Item::Read { addr, len, sha } => (addr, len, sha, "a read differs from what the program saw"),
            Item::Compare { len: 0, .. } => return Ok(()),
            Item::Compare { len, sha } => (ARENA_BASE, len, sha, "its memory differs from the program's checkpoint"),
        };
        if c.waiting() == MAX_WAITING {
            compare_next(c, due)?;
        }
        c.ask_message(&Message::Get { addr, len, digest: true }).map_err(text)?;
        due.push_back((len, sha, what));
        Ok(())
    }
}

/// Length and expected hash of each read that has no answer yet, and what a difference means.
type Due = VecDeque<(u64, [u8; 32], &'static str)>;

/// False if nothing is due.
fn compare_next(c: &mut Connection, due: &mut Due) -> Result<bool, String> {
    let Some((len, sha, what)) = due.pop_front() else { return Ok(false) };
    match c.read_digest(len).map_err(text)? == sha {
        true => Ok(true),
        false => Err(what.into()),
    }
}

fn text(failure: Failure) -> String {
    match failure {
        Failure::Lost(why) | Failure::Bug(why) => why,
        Failure::Refused(r) => session::describe(&r),
    }
}
