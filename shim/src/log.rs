//! Every call since the last checkpoint that changed or read GPU memory.

use crate::mirror::Item;
use regraft_proto::HEADER_LEN;
use std::collections::VecDeque;
use std::time::Instant;

/// Rough memory cost of an entry besides its frame, so that many small entries also reach the limit.
const ENTRY_COST: usize = 128;

pub struct Entry {
    index: u64,
    /// The request as sent. Only its `seq` changes between sessions.
    pub frame: Vec<u8>,
    pub read: Option<Read>,
    checksum: u32,
}

#[derive(Clone, Copy)]
pub struct Read {
    pub addr: u64,
    pub len: u64,
    /// SHA-256 of what the program was given, or none while the read is unanswered.
    pub seen: Option<[u8; 32]>,
}

impl Entry {
    fn compute_checksum(&self) -> u32 {
        let mut h = crc32fast::Hasher::new();
        h.update(&self.index.to_le_bytes());
        // The header is left out, except for the message type.
        h.update(&self.frame[4..6]);
        h.update(&self.frame[HEADER_LEN..]);
        if let Some(Read { seen: Some(sha), .. }) = &self.read {
            h.update(sha);
        }
        h.finalize()
    }
}

#[derive(Default)]
pub struct Log {
    entries: VecDeque<Entry>,
    /// Index of the first entry, and of the next one to be added.
    base: u64,
    next: u64,
    /// Entries before this index are covered by a reply that proves they ran without error.
    confirmed: u64,
    bytes: usize,
    oldest: Option<Instant>,
}

impl Log {
    pub fn push(&mut self, frame: Vec<u8>, read: Option<Read>) {
        self.bytes += frame.len() + ENTRY_COST;
        let mut entry = Entry { index: self.next, frame, read, checksum: 0 };
        entry.checksum = entry.compute_checksum();
        self.entries.push_back(entry);
        self.next += 1;
        self.oldest.get_or_insert_with(Instant::now);
    }

    pub fn last_mut(&mut self) -> Option<&mut Entry> {
        self.entries.back_mut()
    }

    /// Record what the newest entry, a read, returned.
    pub fn answer_last(&mut self, sha: [u8; 32]) {
        if let Some(entry) = self.entries.back_mut() {
            if let Some(read) = &mut entry.read {
                read.seen = Some(sha);
            }
            entry.checksum = entry.compute_checksum();
        }
    }

    pub fn confirm_all(&mut self) {
        self.confirmed = self.next;
    }

    pub fn is_confirmed(&self, index: u64) -> bool {
        index < self.confirmed
    }

    pub fn has_unconfirmed(&self) -> bool {
        self.confirmed < self.next
    }

    /// Check that no entry is missing or altered.
    pub fn verify(&self) -> Result<(), String> {
        let mut expected = self.base;
        for e in &self.entries {
            if e.index != expected {
                return Err(format!("entry {expected} is missing"));
            }
            if e.checksum != e.compute_checksum() {
                return Err(format!("entry {expected} was altered"));
            }
            expected += 1;
        }
        match expected == self.next {
            true => Ok(()),
            false => Err(format!("entry {expected} is missing")),
        }
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = (u64, &mut Entry)> {
        self.entries.iter_mut().map(|e| (e.index, e))
    }

    /// Copies of all entries, for a second server. The program must not be waiting for a read.
    pub fn items(&self) -> impl Iterator<Item = Item> + '_ {
        self.entries.iter().filter_map(|e| match e.read {
            None => Some(Item::Run(e.frame.clone())),
            Some(Read { addr, len, seen }) => seen.map(|sha| Item::Read { addr, len, sha }),
        })
    }

    /// Forget everything, because a checkpoint now covers it.
    pub fn cut(&mut self) {
        self.entries.clear();
        self.base = self.next;
        self.confirmed = self.next;
        self.bytes = 0;
        self.oldest = None;
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn base(&self) -> u64 {
        self.base
    }
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    pub fn oldest(&self) -> Option<Instant> {
        self.oldest
    }

    #[cfg(feature = "fault-injection")]
    pub fn drop_middle(&mut self) -> bool {
        self.entries.remove(self.entries.len() / 2).is_some()
    }
}
