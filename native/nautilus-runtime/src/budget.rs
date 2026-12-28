//! The memory limit in bytes. The reader pays before it reads; leases and tickets give back.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Instant;

use nautilus_core::{Account, Error, Result};

use crate::Graph;

/// Counts what is paid for. Nothing here measures memory: what an operator allocates beyond what was paid for it
/// exceeds the limit unseen.
pub struct Budget {
    limit: u64,
    paid: Mutex<Paid>,
    freed: Condvar,
    waited: AtomicU64,
}

struct Paid {
    now: u64,
    peak: u64,
    closed: bool,
}

/// Bytes of a split, given back when its last ticket is gone.
pub(crate) struct Credit(Arc<Budget>, u64);

impl Drop for Credit {
    fn drop(&mut self) {
        self.0.give_back(self.1);
    }
}

impl Budget {
    /// `fixed` is paid for from the start and never given back.
    pub(crate) fn new(limit: u64, fixed: u64) -> Arc<Budget> {
        let paid = Mutex::new(Paid { now: fixed, peak: fixed, closed: false });
        Arc::new(Budget { limit, paid, freed: Condvar::new(), waited: AtomicU64::new(0) })
    }

    /// Waits until `bytes` more fit, and takes them. Returns false if the run has failed. [`check`] has made sure
    /// that they fit once everything admitted before is done, so this does not wait for ever.
    pub(crate) fn pay(&self, bytes: u64) -> bool {
        let start = Instant::now();
        let paid = self.paid.lock().unwrap_or_else(PoisonError::into_inner);
        let full = |p: &mut Paid| !p.closed && p.now + bytes > self.limit;
        let mut paid = self.freed.wait_while(paid, full).unwrap_or_else(PoisonError::into_inner);
        self.waited.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
        paid.now += bytes;
        paid.peak = paid.peak.max(paid.now);
        !paid.closed
    }

    pub(crate) fn credit(self: &Arc<Self>, bytes: u64) -> Credit {
        Credit(self.clone(), bytes)
    }

    /// Lets the reader go when the run has failed.
    pub(crate) fn close(&self) {
        self.paid.lock().unwrap_or_else(PoisonError::into_inner).closed = true;
        self.freed.notify_all();
    }

    /// Bytes paid for now, and the most there ever were.
    pub(crate) fn paid(&self) -> (u64, u64) {
        let paid = self.paid.lock().unwrap_or_else(PoisonError::into_inner);
        (paid.now, paid.peak)
    }

    pub(crate) fn waited_seconds(&self) -> f64 {
        self.waited.load(Relaxed) as f64 / 1e9
    }
}

impl Account for Budget {
    fn give_back(&self, bytes: u64) {
        let mut paid = self.paid.lock().unwrap_or_else(PoisonError::into_inner);
        // Saturating, because this runs in `drop`. An operator that gives back too much shows in the report.
        paid.now = paid.now.saturating_sub(bytes);
        drop(paid);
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
