//! Hands out GPU addresses. The server never hears about allocations.

use regraft_proto::{ARENA_BASE, ARENA_LEN};
use std::collections::BTreeMap;

const ALIGN: u64 = 256;

#[derive(Default)]
pub struct Memory {
    /// Address and requested size of every live allocation.
    live: BTreeMap<u64, u64>,
    used: u64,
}

impl Memory {
    /// The lowest gap that fits, so that the used part of the arena stays small.
    pub fn alloc(&mut self, size: u64) -> Option<u64> {
        let room = size.checked_next_multiple_of(ALIGN)?;
        let mut at = ARENA_BASE;
        for (&start, &len) in &self.live {
            if start - at >= room {
                break;
            }
            at = start + len.next_multiple_of(ALIGN);
        }
        if ARENA_BASE + ARENA_LEN - at < room {
            return None;
        }
        self.live.insert(at, size);
        self.used = self.used.max(at + room - ARENA_BASE);
        Some(at)
    }

    pub fn free(&mut self, addr: u64) -> bool {
        self.live.remove(&addr).is_some()
    }

    pub fn free_all(&mut self) {
        self.live.clear();
    }

    /// Whether the range lies inside one live allocation.
    pub fn contains(&self, addr: u64, len: u64) -> bool {
        self.live
            .range(..=addr)
            .next_back()
            .is_some_and(|(start, size)| addr - start <= *size && len <= size - (addr - start))
    }

    /// Bytes from the arena base that may hold data. Never shrinks, because freed memory can be
    /// reused and read.
    pub fn used(&self) -> u64 {
        self.used
    }
}
