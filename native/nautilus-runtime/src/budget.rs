//! The memory limit in bytes. The reader pays before it reads; leases and tickets give back.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use nautilus_core::{Account, Error, Lease, Result};

use crate::Graph;

/// How often a reader that waits for bytes looks whether any can still come back.
const LOOK: Duration = Duration::from_millis(50);

/// Counts what is paid for. Nothing here measures memory: what an operator allocates beyond what was paid for it
/// exceeds the limit unseen.
///
/// All bytes are in one of three places: the fixed ones, which stay; those of a split, which its [`Credit`] gives
/// back; and those for state, which wait here until leases take them over and give them back.
pub(crate) struct Budget {
    limit: u64,
    fixed: u64,
    paid: Mutex<Paid>,
    freed: Condvar,
    waited: AtomicU64,
}

struct Paid {
    now: u64,
    peak: u64,
    /// The part of `now` that was paid for state and that no lease has taken over.
    state: u64,
    closed: bool,
}

/// Bytes of a split, given back when this is dropped.
pub(crate) struct Credit(Arc<Budget>, u64);

impl Drop for Credit {
    fn drop(&mut self) {
        self.0.give_back(self.1);
    }
}

impl Budget {
    pub(crate) fn new(limit: u64, fixed: u64) -> Arc<Budget> {
        let paid = Mutex::new(Paid { now: fixed, peak: fixed, state: 0, closed: false });
        Arc::new(Budget { limit, fixed, paid, freed: Condvar::new(), waited: AtomicU64::new(0) })
    }

    fn lock(&self) -> MutexGuard<'_, Paid> {
        self.paid.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Waits until a split of `split` bytes and the `state` that it opens fit, and takes them. `None` if the run has
    /// failed.
    ///
    /// [`check`] has made sure that they fit once everything admitted before is done, which `is_idle` tells. If they
    /// do not fit even then, nothing is left that could give bytes back, so this is an error and no wait without end.
    pub(crate) fn pay(self: &Arc<Self>, split: u64, state: u64, is_idle: impl Fn() -> bool) -> Result<Option<Credit>> {
        let fits = |paid: &Paid| paid.closed || paid.now + split + state <= self.limit;
        let mut paid = self.lock();
        if !fits(&paid) {
            let start = Instant::now();
            while !fits(&paid) {
                let (woken, look) = self.freed.wait_timeout(paid, LOOK).unwrap_or_else(PoisonError::into_inner);
                paid = woken;
                if look.timed_out() && !fits(&paid) {
                    drop(paid);
                    let is_idle = is_idle();
                    // The last bytes may have come back before the answer, so it counts only if they still do not fit.
                    paid = self.lock();
                    if is_idle && !fits(&paid) {
                        return Err(Error::internal(format!(
                            "the reader waits for {} bytes, but all groups that could give them back have closed: an \
                             operator took over less than was paid for them, or has kept a lease",
                            paid.now + split + state - self.limit
                        )));
                    }
                }
            }
            self.waited.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
        }
        if paid.closed {
            return Ok(None);
        }
        paid.now += split + state;
        paid.state += state;
        paid.peak = paid.peak.max(paid.now);
        drop(paid);
        Ok(Some(Credit(self.clone(), split)))
    }

    /// A lease of bytes that were paid for state. `None` if fewer are left: whoever asks takes the bytes of others.
    pub(crate) fn lease(self: &Arc<Self>, bytes: u64) -> Option<Lease> {
        let mut paid = self.lock();
        paid.state = paid.state.checked_sub(bytes)?;
        drop(paid);
        Some(Lease::new(bytes, self.clone()))
    }

    /// Lets the reader go when the run has failed.
    pub(crate) fn close(&self) {
        self.lock().closed = true;
        self.freed.notify_all();
    }

    /// Bytes paid for beside the fixed ones: all of them, and those for state that no lease has taken over.
    pub(crate) fn outstanding(&self) -> (u64, u64) {
        let paid = self.lock();
        (paid.now - self.fixed, paid.state)
    }

    /// The most that was paid for at one time, the fixed bytes included.
    pub(crate) fn peak(&self) -> u64 {
        self.lock().peak
    }

    pub(crate) fn waited_seconds(&self) -> f64 {
        self.waited.load(Relaxed) as f64 / 1e9
    }
}

impl Account for Budget {
    /// Only credits and leases call this, once each with the bytes that they took.
    fn give_back(&self, bytes: u64) {
        self.lock().now -= bytes;
        self.freed.notify_all();
    }
}

/// Refuses a graph for which the reader could wait for ever: when split `r` is to be admitted and everything before it
/// is done, the state that is still open and the split itself must fit beside the fixed bytes.
pub(crate) fn check(graph: &Graph, limit: u64) -> Result<()> {
    let ranks = graph.splits.len();
    // How the open state changes when the split of a rank is admitted.
    let mut change = vec![0i64; ranks + 1];
    for state in &graph.state {
        if state.opens >= state.closes || state.closes > ranks as u64 {
            return Err(Error::internal(format!("state is open from rank {} to {}", state.opens, state.closes)));
        }
        if state.closes != ranks as u64 && !graph.closes.contains(&state.closes) {
            return Err(Error::internal(format!("state closes at rank {}, where no group does", state.closes)));
        }
        change[state.opens as usize] += state.bytes as i64;
        change[state.closes as usize] -= state.bytes as i64;
    }
    let (mut open, mut worst) = (0, (0, 0, 0));
    for (split, change) in graph.splits.iter().zip(change) {
        open += change;
        let needed = open as u64 + split.cost();
        if needed > worst.0 {
            worst = (needed, open as u64, split.cost());
        }
    }
    if graph.fixed_bytes + worst.0 > limit {
        let mb = |bytes: u64| format!("{:.0} MB", bytes as f64 / 1e6);
        return Err(Error::memory(format!(
            "the run needs at least {}: {} for the process, its buffers and connections, {} for open state and {} for \
             one split. The limit is {}",
            mb(graph.fixed_bytes + worst.0),
            mb(graph.fixed_bytes),
            mb(worst.1),
            mb(worst.2),
            mb(limit),
        )));
    }
    Ok(())
}
