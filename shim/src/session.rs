//! The state that outlives every GPU server: memory map, programs, checkpoint and log. It sends calls
//! to the current server, and rebuilds all of it on another one when that server dies.
//! See PROTOCOL.md section 8.

use crate::config::{Config, Stats, Value};
use crate::connection::{encode, Connection, Failure, Refusal};
use crate::cu;
use crate::gate::{Gate, Side};
use crate::log::{Log, Read};
use crate::memory::Memory;
use crate::mirror::{Item, Mirror, Program, Start, Wish};
use crate::ptx;
use regraft_proto::{
    code, Domain, Kernel, Message, ARENA_BASE, ARENA_LEN, MAX_ARGS, MAX_DATA, MIN_CUDA_VERSION, VERSION,
};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};
use zeroize::{Zeroize, Zeroizing};

const MAX_ATTEMPTS: u32 = 10;
/// Digest reads that may wait for a reply at once.
pub const MAX_WAITING: usize = 64;
/// Checkpoints forced by age take at most about 1/20 of the time.
const CHECKPOINT_SHARE: u32 = 20;

type CuResult<T> = Result<T, i32>;

/// What must be equal before a server may take over.
#[derive(Clone, PartialEq, Eq)]
pub struct Identity {
    pub gpu: String,
    pub driver: String,
    pub cuda_version: u32,
}

pub struct Module {
    /// The whole `LOAD` request.
    frame: Vec<u8>,
    pub kernels: Vec<Kernel>,
    /// Whether the PTX confirms each kernel's argument sizes. A kernel without that must not be launched.
    pub checked: Vec<bool>,
    pub unloaded: bool,
}

#[cfg(test)]
impl Module {
    pub fn for_test(kernels: Vec<Kernel>, checked: Vec<bool>) -> Self {
        Self { frame: Vec::new(), kernels, checked, unloaded: false }
    }
}

/// Two slots, so that a failed transfer never harms the good copy.
struct Checkpoint {
    /// Shared with the thread that copies the good one to a second server.
    slots: [Arc<Vec<u8>>; 2],
    active: usize,
    sha: [u8; 32],
}

/// Why one attempt to rebuild did not succeed.
pub enum Attempt {
    /// This server cannot be used. Try another.
    Unusable(String),
    Stop(&'static str, String),
    /// A call the program has not yet had an answer for failed, as it would have without Regraft.
    Program(i32),
}

impl std::fmt::Display for Attempt {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Self::Unusable(why) => f.write_str(why),
            Self::Stop(reason, details) => write!(f, "{reason}: {details}"),
            Self::Program(code) => write!(f, "CUDA error {code}"),
        }
    }
}

struct Timing {
    connect: Duration,
    restore: Duration,
    replay: Duration,
}

pub struct Session {
    config: Arc<Config>,
    /// The settings' list, and every server that the program was moved to.
    servers: Vec<String>,
    stats: Stats,
    gate: Arc<Gate>,
    mirror: Arc<Mirror>,
    connection: Option<Connection>,
    /// Position in the server list.
    server: usize,
    identity: Option<Identity>,
    pub memory: Memory,
    pub modules: BTreeMap<u32, Module>,
    next_module: u32,
    checkpoint: Checkpoint,
    checkpoint_cost: Duration,
    log: Log,
    /// Set once by a fatal error or a stop. Every later call returns it.
    failed: Option<i32>,
    #[cfg(feature = "fault-injection")]
    fault: Option<String>,
}

impl Session {
    pub fn new(config: Config) -> Self {
        let gate = Arc::new(Gate::default());
        let (config, stats) = (Arc::new(config), Stats::open());
        let mirror = Mirror::new(config.clone(), stats.clone(), gate.clone());
        let orders = mirror.clone();
        if let Err(e) = gate.listen(&config.run_dir, move |line| orders.order(line)) {
            crate::say(&format!("cannot listen for hooks in {}: {e}", config.run_dir.display()));
        }
        Self {
            servers: config.servers.clone(),
            config,
            stats,
            gate,
            mirror,
            connection: None,
            server: 0,
            identity: None,
            memory: Memory::default(),
            modules: BTreeMap::new(),
            next_module: 1,
            checkpoint: Checkpoint { slots: Default::default(), active: 0, sha: Sha256::digest([]).into() },
            checkpoint_cost: Duration::ZERO,
            log: Log::default(),
            failed: None,
            #[cfg(feature = "fault-injection")]
            fault: std::env::var("REGRAFT_FAULT").ok(),
        }
    }

    pub fn check(&self) -> CuResult<()> {
        self.failed.map_or(Ok(()), Err)
    }

    pub fn identity(&mut self) -> CuResult<Identity> {
        if self.identity.is_none() {
            self.ensure_connected()?;
        }
        self.identity.clone().ok_or(cu::UNKNOWN)
    }

    // ---- Calls ----

    /// A call that changes GPU memory and has no reply.
    pub fn run(&mut self, message: &Message) -> CuResult<()> {
        self.check()?;
        let mut frame = encode(message).map_err(|e| self.fail(e))?;
        if !self.config.log_on {
            self.ensure_connected()?;
            let sent = self.connection.as_mut().expect("just connected").post(&mut frame);
            return sent.map_err(|e| self.fail(e));
        }
        self.tend();
        self.mirror.push(|| Item::Run(frame.clone()));
        self.log.push(frame, None);
        self.drop_stale_connection();
        if let (Some(connection), Some(entry)) = (&mut self.connection, self.log.last_mut()) {
            if let Err(e) = connection.post(&mut entry.frame) {
                self.handle(e)?;
            }
        }
        // While a point is being taken, the log alone is enough. Otherwise a rebuild also sends this entry.
        if self.connection.is_none() && !self.gate.is_shut() {
            self.ensure_connected()?;
        }
        match self.log.bytes() >= self.config.log_limit {
            true => self.take_checkpoint(),
            false => Ok(()),
        }
    }

    pub fn write(&mut self, addr: u64, data: &[u8]) -> CuResult<()> {
        let mut at = addr;
        for piece in data.chunks(MAX_DATA) {
            self.run(&Message::Put { addr: at, data: piece.to_vec() })?;
            at += piece.len() as u64;
        }
        Ok(())
    }

    pub fn read(&mut self, addr: u64, len: u64) -> CuResult<Vec<u8>> {
        self.check()?;
        let mut frame = encode(&Message::Get { addr, len, digest: false }).map_err(|e| self.fail(e))?;
        self.tend();
        if self.config.log_on {
            self.log.push(frame.clone(), Some(Read { addr, len, seen: None }));
        }
        let mut data = Vec::new();
        let sha = self.ask(|c| {
            c.ask(&mut frame)?;
            c.read_range(len, &mut data)
        })?;
        if self.config.log_on {
            self.log.answer_last(sha);
            self.mirror.push(|| Item::Read { addr, len, sha });
        }
        self.log.confirm_all();
        self.checkpoint_if_old()?;
        Ok(data)
    }

    pub fn sync(&mut self) -> CuResult<()> {
        self.check()?;
        self.tend();
        self.ask(Connection::sync)?;
        self.log.confirm_all();
        self.checkpoint_if_old()
    }

    /// Returns the module's ID.
    pub fn load(&mut self, ptx: Vec<u8>) -> CuResult<u32> {
        self.check()?;
        self.tend();
        let id = self.next_module;
        self.next_module += 1;
        let declared = ptx::argument_sizes(&ptx);
        let mut frame = encode(&Message::Load { module: id, ptx }).map_err(|e| self.fail(e))?;
        let kernels = self.ask(|c| match load(c, id, &mut frame) {
            // This error ends neither the session nor the program.
            Err(Failure::Refused(r)) if !r.fatal => Ok(Err(r)),
            other => other.map(Ok),
        })?;
        let kernels = kernels.map_err(|r| {
            crate::say(&format!("module not loaded: {}", r.message));
            match r.domain {
                Domain::Regraft if r.code == code::UNSUPPORTED_PTX => cu::NOT_SUPPORTED,
                _ => cuda_code(r.code),
            }
        })?;
        let mut checked = Vec::new();
        for kernel in &kernels {
            let sizes = declared.get(kernel.name.as_bytes()).and_then(Option::as_ref);
            if sizes.is_some_and(|sizes| !sizes.iter().eq(kernel.args.iter().map(|(_, size)| size))) {
                let details = format!("LOADED and the PTX disagree about the arguments of {}", kernel.name);
                return Err(self.stop("PROTOCOL_BUG", &details));
            }
            checked.push(sizes.is_some());
        }
        self.mirror.push(|| Item::Load(Program { id, frame: frame.clone(), kernels: kernels.clone() }));
        self.modules.insert(id, Module { frame, kernels, checked, unloaded: false });
        Ok(id)
    }

    /// The module is reloaded after a rebuild for as long as the log may refer to it.
    pub fn unload(&mut self, id: u32) {
        if let Some(module) = self.modules.get_mut(&id) {
            module.unloaded = true;
        }
        if self.log.len() == 0 {
            self.forget_unloaded();
        }
    }

    fn forget_unloaded(&mut self) {
        self.modules.retain(|_, m| !m.unloaded);
    }

    // ---- Checkpoint ----

    fn checkpoint_if_old(&mut self) -> CuResult<()> {
        let (Some(age), Some(oldest)) = (self.config.checkpoint_age, self.log.oldest()) else { return Ok(()) };
        // A second server that still reads the one before would make this a third copy in memory.
        let due = oldest.elapsed() >= age.max(self.checkpoint_cost * CHECKPOINT_SHARE) && !self.mirror.is_restoring();
        match due {
            true => self.take_checkpoint(),
            false => Ok(()),
        }
    }

    /// Make sure that no second server still reads a slot, because three checkpoints may not fit into memory.
    fn free_slot(&self, slot: usize) {
        let slot = &self.checkpoint.slots[slot];
        if Arc::strong_count(slot) > 1 {
            self.mirror.drop_copy("it got the checkpoint too slowly");
            let start = Instant::now();
            while Arc::strong_count(slot) > 1 && start.elapsed() < Duration::from_secs(2) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }

    fn take_checkpoint(&mut self) -> CuResult<()> {
        let used_len = self.memory.used();
        let stats = self.stats.clone();
        let spare = 1 - self.checkpoint.active;
        self.free_slot(spare);
        let mut slot = Arc::try_unwrap(std::mem::take(&mut self.checkpoint.slots[spare])).unwrap_or_default();
        let result = self.ask(|c| {
            // Time only the transfer that succeeds. Queued kernels must finish first, and a server that
            // dies here means a rebuild. Neither is the checkpoint's cost, which sets when the next is due.
            c.sync()?;
            stats.event("checkpoint_begin", &[("bytes", Value::Int(used_len))]);
            let start = Instant::now();
            c.ask_message(&Message::Checkpoint { used_len })?;
            let sha = c.read_range(used_len, &mut slot)?;
            Ok((sha, start.elapsed()))
        });
        self.checkpoint.slots[spare] = Arc::new(slot);
        (self.checkpoint.sha, self.checkpoint_cost) = result?;
        self.checkpoint.active = spare;
        self.mirror.push(|| Item::Compare { len: used_len, sha: self.checkpoint.sha });
        self.log.cut();
        self.forget_unloaded();
        let ms = self.checkpoint_cost.as_millis() as u64;
        self.stats.event("checkpoint_end", &[("bytes", Value::Int(used_len)), ("ms", Value::Int(ms))]);
        Ok(())
    }

    // ---- Sending, and losing a server ----

    /// Send a request and wait for its reply, on as many servers as it takes.
    fn ask<T>(&mut self, mut request: impl FnMut(&mut Connection) -> Result<T, Failure>) -> CuResult<T> {
        let mut losses = 0;
        loop {
            self.ensure_connected()?;
            let connection = self.connection.as_mut().expect("just connected");
            match request(connection) {
                Ok(reply) => return Ok(reply),
                Err(e) => {
                    let by_hook = !connection.is_current();
                    self.handle(e)?;
                    losses += !by_hook as u32;
                    if losses == MAX_ATTEMPTS {
                        return Err(self.stop("NO_SERVER", &format!("one request lost {losses} servers in a row")));
                    }
                }
            }
        }
    }

    /// Deal with a failed request. `Ok` means the connection is gone and a rebuild can follow.
    fn handle(&mut self, failure: Failure) -> CuResult<()> {
        let by_hook = self.connection.take().is_some_and(|c| !c.is_current());
        match failure {
            Failure::Lost(why) => {
                let why = if by_hook { "closed by a hook" } else { &why };
                self.stats.event("server_lost", &[("reason", Value::Text(why))]);
                if !self.config.log_on {
                    return Err(self.stop("NO_SERVER", &format!("{why}, and recovery is off")));
                }
                // A hook says nothing about the server, so stay with it.
                if !by_hook {
                    self.server = (self.server + 1) % self.servers.len();
                }
                Ok(())
            }
            Failure::Bug(why) => Err(self.stop("PROTOCOL_BUG", &why)),
            Failure::Refused(r) => match r.domain {
                Domain::Cuda => {
                    let code = cuda_code(r.code);
                    self.failed = Some(code);
                    self.mirror.close();
                    Err(code)
                }
                Domain::Regraft => Err(self.stop("PROTOCOL_BUG", &describe(&r))),
            },
        }
    }

    /// For failures that no rebuild can follow.
    fn fail(&mut self, failure: Failure) -> i32 {
        match self.handle(failure) {
            Err(code) => code,
            Ok(()) => self.stop("NO_SERVER", "connection lost"),
        }
    }

    fn stop(&mut self, reason: &str, details: &str) -> i32 {
        self.connection = None;
        self.mirror.close();
        if self.failed.is_none() {
            crate::say(&format!("stopped: {reason}: {}", details.replace('\n', " ")));
        }
        *self.failed.insert(cu::UNKNOWN)
    }

    fn drop_stale_connection(&mut self) {
        if self.connection.as_ref().is_some_and(|c| !c.is_current()) {
            self.stats.event("server_lost", &[("reason", Value::Text("closed by a hook"))]);
            self.connection = None;
        }
    }

    // ---- A second server that follows the program ----

    /// Do what the mirror waits for. Only between two calls, when every read in the log has its answer.
    fn tend(&mut self) {
        match self.mirror.wish() {
            Wish::Nothing => {}
            Wish::Start => {
                let copy =
                    |(id, m): (&u32, &Module)| Program { id: *id, frame: m.frame.clone(), kernels: m.kernels.clone() };
                let Checkpoint { slots, active, sha } = &self.checkpoint;
                let programs = self.modules.iter().map(copy).collect();
                self.mirror.start(Start { programs, data: slots[*active].clone(), sha: *sha }, &self.log);
            }
            Wish::Change => {
                let start = Instant::now();
                // The old server stays until the new one has proven itself. If that fails, nothing changes.
                if let Some(Ok((connection, server, left))) = self.mirror.take(false) {
                    self.adopt(connection, &server);
                    let fields = [
                        ("server", Value::Text(&server)),
                        ("pause_ms", Value::Int(start.elapsed().as_millis() as u64)),
                        ("entries", Value::Int(left as u64)),
                    ];
                    self.stats.event("moved", &fields);
                }
            }
        }
    }

    /// Go on with the second server, if it follows the program. Otherwise a rebuild must follow.
    fn take_over(&mut self) -> bool {
        let start = Instant::now();
        let taken = self.mirror.take(true);
        let Some(Ok((connection, server, left))) = taken else {
            // A server that just failed as the second one is not the first to try.
            if taken.is_some() && self.mirror.server() == self.servers[self.server] {
                self.server = (self.server + 1) % self.servers.len();
            }
            self.mirror.clear_main();
            // If the user wants the program on another server, that one may be the only one left.
            if let Some(server) = self.mirror.target().filter(|server| !self.servers.contains(server)) {
                self.servers.push(server);
            }
            return false;
        };
        self.adopt(connection, &server);
        let ms = start.elapsed().as_millis() as u64;
        let fields = [
            ("server", Value::Text(&server)),
            ("connect_ms", Value::Int(0)),
            ("restore_ms", Value::Int(0)),
            ("replay_ms", Value::Int(ms)),
            ("entries", Value::Int(left as u64)),
            ("standby", Value::Int(1)),
        ];
        self.stats.event("rebuilt", &fields);
        true
    }

    /// The new server has run every entry without error, and gave every read the same answer.
    fn adopt(&mut self, connection: Connection, server: &str) {
        self.server = self.servers.iter().position(|name| name == server).unwrap_or_else(|| {
            self.servers.push(server.into());
            self.servers.len() - 1
        });
        self.mirror.set_main(server, connection.epoch(), &self.identity);
        self.connection = Some(connection);
        self.log.confirm_all();
    }

    // ---- Rebuild ----

    fn ensure_connected(&mut self) -> CuResult<()> {
        self.check()?;
        self.drop_stale_connection();
        if self.connection.is_some() {
            return Ok(());
        }
        let first = self.identity.is_none();
        if !first && !self.config.log_on {
            return Err(self.stop("NO_SERVER", "connection lost, and recovery is off"));
        }
        #[cfg(feature = "fault-injection")]
        if !first {
            self.inject_fault();
        }
        if !first && self.take_over() {
            return Ok(());
        }
        let mut attempts = 0;
        // The latest reason for each server, because the last attempt alone may hide the real problem.
        let mut reasons = BTreeMap::new();
        loop {
            let epoch = self.gate.wait_open();
            let name = self.servers[self.server].clone();
            let why = match self.try_rebuild(&name, epoch) {
                Ok((connection, timing)) => {
                    self.mirror.set_main(&name, connection.epoch(), &self.identity);
                    self.connection = Some(connection);
                    // The final SYNC of a rebuild covers every entry.
                    self.log.confirm_all();
                    if !first {
                        self.report_rebuilt(&name, &timing);
                    }
                    return Ok(());
                }
                Err(Attempt::Unusable(why)) => why,
                Err(Attempt::Stop(reason, details)) => return Err(self.stop(reason, &details)),
                Err(Attempt::Program(code)) => {
                    self.failed = Some(code);
                    self.mirror.close();
                    return Err(code);
                }
            };
            if !self.gate.is_current(epoch) {
                continue;
            }
            attempts += 1;
            reasons.insert(name, why);
            if attempts == MAX_ATTEMPTS {
                let reasons: Vec<_> = reasons.iter().map(|(name, why)| format!("{name}: {why}")).collect();
                return Err(self.stop("NO_SERVER", &format!("{attempts} attempts failed; {}", reasons.join("; "))));
            }
            let count = self.servers.len();
            self.server = (self.server + 1) % count;
            if (attempts as usize).is_multiple_of(count) {
                std::thread::sleep(Duration::from_secs(1));
            }
        }
    }

    fn try_rebuild(&mut self, server: &str, epoch: u64) -> Result<(Connection, Timing), Attempt> {
        let start = Instant::now();
        let mut c = Connection::open(server, self.config.tls.of(server), &self.gate, epoch, Side::Program)
            .map_err(before_replay)?;
        self.identity = Some(greet(&mut c, &self.config, &self.identity)?);
        let connected = Instant::now();
        let Checkpoint { slots, active, sha } = &self.checkpoint;
        let modules = self.modules.iter_mut().map(|(id, m)| (*id, &mut m.frame, &m.kernels));
        restore(&mut c, modules, &slots[*active], sha)?;
        let restored = Instant::now();
        self.replay(&mut c)?;
        let timing = Timing { connect: connected - start, restore: restored - connected, replay: restored.elapsed() };
        Ok((c, timing))
    }

    /// Step 4: the log. Ends with a `SYNC`, so that errors in replayed calls surface here.
    fn replay(&mut self, c: &mut Connection) -> Result<(), Attempt> {
        self.log.verify().map_err(|e| Attempt::Stop("LOG_DAMAGED", e))?;
        let first_seq = c.next_seq();
        let result = replay_entries(c, &mut self.log).and_then(|mismatch| match mismatch {
            Some(index) => Ok(Some(index)),
            None => c.sync().map(|()| None),
        });
        match result {
            Ok(None) => Ok(()),
            Ok(Some(index)) => {
                Err(diverged(format!("the read in log entry {index} differs from what the program saw")))
            }
            Err(Failure::Refused(r)) if r.domain == Domain::Cuda => {
                // Each entry took one sequence number, in order.
                let index = r.failed_seq.checked_sub(first_seq).filter(|i| *i < self.log.len() as u64);
                let confirmed = match index {
                    Some(i) => self.log.is_confirmed(self.log.base() + i),
                    // The server cannot name the entry. Blame a call the program has no answer for, if there is one.
                    None => !self.log.has_unconfirmed(),
                };
                match confirmed {
                    true => Err(diverged(format!("a call that worked before now fails: {}", describe(&r)))),
                    false => Err(Attempt::Program(cuda_code(r.code))),
                }
            }
            Err(other) => Err(before_replay(other)),
        }
    }

    fn report_rebuilt(&mut self, server: &str, t: &Timing) {
        let ms = |d: Duration| Value::Int(d.as_millis() as u64);
        self.stats.event(
            "rebuilt",
            &[
                ("server", Value::Text(server)),
                ("connect_ms", ms(t.connect)),
                ("restore_ms", ms(t.restore)),
                ("replay_ms", ms(t.replay)),
                ("entries", Value::Int(self.log.len() as u64)),
            ],
        );
    }

    /// Applied once. If there is nothing to damage yet, it waits for the next rebuild.
    #[cfg(feature = "fault-injection")]
    fn inject_fault(&mut self) {
        let done = match self.fault.as_deref() {
            Some("drop-log-entry") => self.log.drop_middle(),
            Some("damage-checkpoint") => {
                let slot = Arc::make_mut(&mut self.checkpoint.slots[self.checkpoint.active]);
                let middle = slot.len() / 2;
                slot.get_mut(middle).map(|b| *b ^= 1).is_some()
            }
            _ => false,
        };
        if done {
            self.fault = None;
        }
    }
}

/// `HELLO`, and step 1 of a rebuild: compare the server with the first one.
pub fn greet(c: &mut Connection, config: &Config, first: &Option<Identity>) -> Result<Identity, Attempt> {
    let mut hello = Message::Hello { version: VERSION, secret: *config.secret, base: ARENA_BASE, arena_len: ARENA_LEN };
    // Holds the secret, so it is overwritten afterwards.
    let mut frame = Zeroizing::new(encode(&hello).map_err(before_replay)?);
    if let Message::Hello { secret, .. } = &mut hello {
        secret.zeroize();
    }
    let reply = c.ask(&mut frame).and_then(|()| c.reply()).map_err(|e| match e {
        // Every error in reply to HELLO means "try the next server".
        Failure::Refused(r) => Attempt::Unusable(describe(&r)),
        other => before_replay(other),
    })?;
    let Message::Welcome { version, cuda_version, base, arena_len, gpu, driver, .. } = reply else {
        return Err(Attempt::Stop("PROTOCOL_BUG", "unexpected reply to HELLO".into()));
    };
    if (version, base, arena_len) != (VERSION, ARENA_BASE, ARENA_LEN) || cuda_version < MIN_CUDA_VERSION {
        return Err(Attempt::Unusable("wrong protocol version, GPU address or CUDA version".into()));
    }
    c.setup_done();
    let identity = Identity { gpu, driver, cuda_version };
    match first {
        Some(first) if *first != identity => Err(Attempt::Unusable(format!(
            "it has {}, driver {}, CUDA {}, but the first server had {}, driver {}, CUDA {}",
            identity.gpu, identity.driver, identity.cuda_version, first.gpu, first.driver, first.cuda_version
        ))),
        _ => Ok(identity),
    }
}

/// Steps 2 and 3: programs, then the checkpoint.
pub fn restore<'a>(
    c: &mut Connection,
    modules: impl Iterator<Item = (u32, &'a mut Vec<u8>, &'a Vec<Kernel>)>,
    data: &[u8],
    sha: &[u8; 32],
) -> Result<(), Attempt> {
    for (id, frame, expected) in modules {
        let kernels = load(c, id, frame).map_err(|e| match e {
            // The module loaded before, so the fault is this server's, such as a GPU without free memory. Another may do.
            Failure::Refused(r) => Attempt::Unusable(format!("module {id} does not load there: {}", describe(&r))),
            other => before_replay(other),
        })?;
        if kernels != *expected {
            return Err(diverged(format!("module {id} loaded with different kernels")));
        }
    }
    if <[u8; 32]>::from(Sha256::digest(data)) != *sha {
        return Err(Attempt::Stop("CHECKPOINT_DAMAGED", "the stored checkpoint does not match its SHA-256".into()));
    }
    if data.is_empty() {
        return Ok(());
    }
    let mut send = || {
        let mut addr = ARENA_BASE;
        for piece in data.chunks(MAX_DATA) {
            c.post(&mut encode(&Message::Put { addr, data: piece.to_vec() })?)?;
            addr += piece.len() as u64;
        }
        let len = data.len() as u64;
        c.ask_message(&Message::Get { addr: ARENA_BASE, len, digest: true })?;
        c.read_digest(len)
    };
    match send().map_err(before_replay)? == *sha {
        true => Ok(()),
        // Our copy was just checked, so the fault is on the other side.
        false => Err(Attempt::Unusable("the restored checkpoint does not match".into())),
    }
}

pub fn load(c: &mut Connection, id: u32, frame: &mut [u8]) -> Result<Vec<Kernel>, Failure> {
    c.ask(frame)?;
    let Message::Loaded { module, kernels } = c.reply()? else {
        return Err(Failure::Bug("unexpected reply to LOAD".into()));
    };
    let fits = |k: &Kernel| {
        let end = |&(offset, size): &(u32, u32)| offset as u64 + size as u64;
        k.args_len as usize <= MAX_ARGS && k.args.iter().all(|a| end(a) <= k.args_len as u64)
    };
    if module != id || !kernels.iter().all(fits) {
        return Err(Failure::Bug("LOADED does not make sense".into()));
    }
    Ok(kernels)
}

/// Send every entry in order. Returns the index of the first read whose result differs, if any.
fn replay_entries(c: &mut Connection, log: &mut Log) -> Result<Option<u64>, Failure> {
    /// Index, length and hash of each read whose digest is due.
    type Due = VecDeque<(u64, u64, [u8; 32])>;
    fn check_next(c: &mut Connection, due: &mut Due) -> Result<Option<u64>, Failure> {
        let Some((index, len, sha)) = due.pop_front() else { return Ok(None) };
        Ok((c.read_digest(len)? != sha).then_some(index))
    }
    let mut due = Due::new();
    for (index, entry) in log.iter_mut() {
        match entry.read {
            None => c.post(&mut entry.frame)?,
            // The program is still waiting for this one, always the last entry. It is sent again after the rebuild.
            Some(Read { seen: None, .. }) => {}
            Some(Read { addr, len, seen: Some(sha) }) => {
                if c.waiting() == MAX_WAITING {
                    if let Some(index) = check_next(c, &mut due)? {
                        return Ok(Some(index));
                    }
                }
                c.ask_message(&Message::Get { addr, len, digest: true })?;
                due.push_back((index, len, sha));
            }
        }
    }
    while !due.is_empty() {
        if let Some(index) = check_next(c, &mut due)? {
            return Ok(Some(index));
        }
    }
    Ok(None)
}

/// How a failure outside the log replay ends an attempt.
fn before_replay(failure: Failure) -> Attempt {
    match failure {
        Failure::Lost(why) => Attempt::Unusable(why),
        Failure::Bug(why) => Attempt::Stop("PROTOCOL_BUG", why),
        Failure::Refused(r) if r.domain == Domain::Cuda => Attempt::Unusable(describe(&r)),
        Failure::Refused(r) => Attempt::Stop("PROTOCOL_BUG", describe(&r)),
    }
}

fn diverged(details: String) -> Attempt {
    Attempt::Stop("REPLAY_DIVERGED", details)
}

pub fn describe(r: &Refusal) -> String {
    let domain = if r.domain == Domain::Cuda { "CUDA" } else { "server" };
    format!("{domain} error {}: {}", r.code, r.message)
}

/// Success is not an error, whatever the server says.
fn cuda_code(code: u32) -> i32 {
    i32::try_from(code).ok().filter(|c| *c != 0).unwrap_or(cu::UNKNOWN)
}
