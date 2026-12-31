//! Connections whose client has not shown a secret yet. Anyone can open these, so their number is limited, and they
//! hold no session slot and no GPU memory.
//!
//! When there are too many, the oldest connection of the address with the most is closed. A real client shows its
//! secret within a few round trips and leaves this list, so neither idle connections nor one busy address push it
//! out. An address is never refused as such, because all forks of a machine may share one.

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, Shutdown, TcpStream};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::Duration;

/// Connections that may wait here at once.
const MAX_WAITING: usize = 64;
/// Children that still have to end after their connection was closed.
const MAX_ENDING: usize = 64;

#[derive(Default)]
pub struct Strangers {
    state: Mutex<State>,
    one_ended: Condvar,
}

#[derive(Default)]
struct State {
    next: u64,
    /// Oldest first.
    waiting: Vec<Waiting>,
    /// Tickets of connections closed here whose child has not ended yet.
    ending: Vec<u64>,
}

struct Waiting {
    ticket: u64,
    address: IpAddr,
    /// A second handle, to close the connection under the child, which then ends.
    stream: TcpStream,
}

impl Strangers {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Returns a ticket for `ended`, or `None` if the connection cannot be served.
    pub fn admit(&self, stream: &TcpStream) -> Option<u64> {
        let handle = stream.try_clone().ok()?;
        let address = stream.peer_addr().map_or(IpAddr::V4(Ipv4Addr::UNSPECIFIED), |a| network(a.ip()));
        let mut s = self.lock();
        if s.waiting.len() >= MAX_WAITING {
            // Under a flood, children end more slowly than connections arrive. New ones then wait in the kernel.
            let full = |s: &mut State| s.ending.len() >= MAX_ENDING;
            let (after, waited) =
                self.one_ended.wait_timeout_while(s, Duration::from_secs(1), full).unwrap_or_else(|e| e.into_inner());
            if waited.timed_out() {
                return None;
            }
            s = after;
        }
        if s.waiting.len() >= MAX_WAITING {
            let addresses: Vec<IpAddr> = s.waiting.iter().map(|w| w.address).collect();
            let closed = s.waiting.remove(oldest_of_the_most(&addresses));
            let _ = closed.stream.shutdown(Shutdown::Both);
            s.ending.push(closed.ticket);
        }
        let ticket = s.next;
        s.next += 1;
        s.waiting.push(Waiting { ticket, address, stream: handle });
        Some(ticket)
    }

    /// The client has shown a secret, or its child has ended. May be called twice.
    pub fn ended(&self, ticket: u64) {
        let mut s = self.lock();
        s.waiting.retain(|w| w.ticket != ticket);
        s.ending.retain(|t| *t != ticket);
        self.one_ended.notify_one();
    }
}

/// One customer usually gets a whole /64 of IPv6 addresses, so those count as one.
fn network(address: IpAddr) -> IpAddr {
    match address.to_canonical() {
        IpAddr::V6(a) => IpAddr::V6((u128::from(a) >> 64 << 64).into()),
        v4 => v4,
    }
}

/// The index of the first entry of the address that has the most entries. The list is not empty.
fn oldest_of_the_most(addresses: &[IpAddr]) -> usize {
    let mut counts = HashMap::new();
    for address in addresses {
        *counts.entry(address).or_insert(0) += 1;
    }
    let most = counts.values().max().copied().unwrap_or(0);
    addresses.iter().position(|a| counts[a] == most).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_busy_address_loses_its_own_connections() {
        let list = |hosts: &[u8]| hosts.iter().map(|h| IpAddr::V4(Ipv4Addr::new(192, 0, 2, *h))).collect::<Vec<_>>();
        assert_eq!(oldest_of_the_most(&list(&[1, 2, 2, 3])), 1);
        assert_eq!(oldest_of_the_most(&list(&[1, 2, 3, 3, 2])), 1);
        assert_eq!(oldest_of_the_most(&list(&[1, 2, 3])), 0);
        let network = |a: &str| network(a.parse().unwrap()).to_string();
        assert_eq!(network("2001:db8:1:2:3:4:5:6"), "2001:db8:1:2::");
        assert_eq!(network("::ffff:192.0.2.1"), "192.0.2.1");
    }
}
