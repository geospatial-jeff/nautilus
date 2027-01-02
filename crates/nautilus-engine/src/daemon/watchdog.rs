//! Watchdog, one-job slot, and one-shot flag primitives for the worker daemon.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use nautilus_core::lock;

use super::Shared;

/// How long a job may take to end once it is told to stop, before the process ends. `main` gave a task as long.
pub(super) const ABORT_GRACE: Duration = Duration::from_secs(10);

/// How often the watchdog looks at the jobs.
pub(super) const TICK: Duration = Duration::from_millis(250);

/// The daemon's one place for a job. It is given up once: by [`Slot::free`], or when this is dropped.
pub(super) struct Slot<'a> {
    busy: &'a AtomicBool,
    is_free: Cell<bool>,
}

impl<'a> Slot<'a> {
    /// The slot, unless another job has it.
    pub(super) fn take(busy: &'a AtomicBool) -> Option<Slot<'a>> {
        (!busy.swap(true, SeqCst)).then(|| Slot { busy, is_free: Cell::new(false) })
    }

    pub(super) fn free(&self) {
        // Not twice: the second time it would be the slot of the job that came after.
        if !self.is_free.replace(true) {
            self.busy.store(false, SeqCst);
        }
    }
}

impl Drop for Slot<'_> {
    fn drop(&mut self) {
        self.free();
    }
}

/// Something that happens once, and for which a thread can wait.
#[derive(Default)]
pub(super) struct Flag {
    is_set: Mutex<bool>,
    changed: Condvar,
}

impl Flag {
    pub(super) fn set(&self) {
        *lock(&self.is_set) = true;
        self.changed.notify_all();
    }

    /// Waits until it is set, at most for `patience`, and returns whether it is.
    pub(super) fn wait(&self, patience: Duration) -> bool {
        let waited = self.changed.wait_timeout_while(lock(&self.is_set), patience, |is_set| !*is_set);
        *waited.unwrap_or_else(PoisonError::into_inner).0
    }
}

/// Sets a flag when it is dropped, so that a thread which waits for the flag is not left waiting by a panic.
pub(super) struct SetAtEnd<'a>(pub(super) &'a Flag);

impl Drop for SetAtEnd<'_> {
    fn drop(&mut self) {
        self.0.set();
    }
}

/// How the watchdog knows that the thread of a caller is wedged.
///
/// A thread is watched from the moment it is told to stop, and for the whole of its run. While it is watched, it must
/// show at least every [`ABORT_GRACE`] that it gets on ([`Watch::look`]), or end. The runtime looks at its `cancel`
/// a few times a second until the run is told to stop or to end, and not once after that, so a run that is still
/// there ten seconds after its last look has threads that do not come back.
///
/// The time is counted by the watchdog in its own ticks and not read from a clock: a process that was suspended for
/// a minute has not been wedged for a minute.
#[derive(Default)]
pub(super) struct Watch {
    is_watched: AtomicBool,
    /// Counted up at every sign that the thread gets on.
    looks: AtomicU64,
    /// [`Watch::looks`] at the last tick of the watchdog.
    seen: AtomicU64,
    /// Microseconds of ticks since the looks last changed.
    stale: AtomicU64,
    pub(super) is_over: AtomicBool,
}

impl Watch {
    /// From now on the thread must look or end. Called again, it is a look.
    pub(super) fn watched(&self) {
        // First, so that the time counts from now.
        self.look();
        self.is_watched.store(true, SeqCst);
    }

    /// The thread gets on.
    pub(super) fn look(&self) {
        self.looks.fetch_add(1, SeqCst);
    }

    /// One tick of the watchdog, `passed` after the one before: whether the thread is wedged.
    pub(super) fn tick(&self, passed: Duration) -> bool {
        let looks = self.looks.load(SeqCst);
        if !self.is_watched.load(SeqCst) || self.seen.swap(looks, SeqCst) != looks {
            self.stale.store(0, SeqCst);
            return false;
        }
        let passed = passed.as_micros() as u64;
        self.stale.fetch_add(passed, SeqCst) + passed >= ABORT_GRACE.as_micros() as u64
    }
}

/// Says that the thread of a watch has ended, when it is dropped.
pub(super) struct Over<'a>(pub(super) &'a Watch);

impl Drop for Over<'_> {
    fn drop(&mut self) {
        self.0.is_over.store(true, SeqCst);
    }
}

/// Looks at the threads of all callers every [`TICK`] until the daemon is over, and calls `wedged` for one that is
/// watched and has neither looked nor ended for [`ABORT_GRACE`].
pub(super) fn watchdog(shared: &Shared, wedged: &dyn Fn()) {
    let mut last = Instant::now();
    while !shared.is_over.load(SeqCst) {
        std::thread::park_timeout(TICK);
        // A tick that comes late counts as two at most: the process may have been suspended, and its threads with it.
        let passed = last.elapsed().min(2 * TICK);
        last = Instant::now();
        let mut watches = lock(&shared.watches);
        watches.retain(|watch| !watch.is_over.load(SeqCst));
        if watches.iter().any(|watch| watch.tick(passed)) {
            wedged();
        }
    }
}

/// What the watchdog does about a job that does not end. Nothing gentler is left: the threads of the job do not
/// come back, and as long as they are there the other processes of the run wait for this one and the daemon closes
/// every later caller.
pub(super) fn end_the_process() {
    let grace = ABORT_GRACE.as_secs();
    tracing::error!(grace_secs = grace, "worker job did not end within abort grace; exiting process");
    eprintln!("nautilus worker: a job did not end within {grace}s of being told to stop; the process ends");
    std::process::exit(1);
}
