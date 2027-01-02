//! Tracks daemon `Heartbeat` and `Finished` controls during and after a multi-process run.

use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use nautilus_core::lock;
use nautilus_net::Control;

use crate::LOOK;
use crate::figures::Others;
use crate::protocol::Message;

use super::Asked;

/// Which daemons have said that their part of the run is over. A thread of the connections writes it, and the calling
/// thread waits on it.
pub(super) struct Ended {
    /// Per worker.
    daemons: Mutex<Vec<bool>>,
    changed: Condvar,
}

impl Ended {
    pub(super) fn new(workers: usize) -> Ended {
        Ended { daemons: Mutex::new(vec![false; workers]), changed: Condvar::new() }
    }

    /// Takes a control that process `process` sent during the run: its figures, which go to `figures`, and with the
    /// last of them the word that it has finished. Never waits for more than a lock that is held for a copy.
    pub(super) fn take(&self, process: usize, control: &Control, figures: &Others) {
        let Some(worker) = process.checked_sub(1) else { return };
        // A control that is no message, or none that a daemon sends during a run, has nothing that could be used.
        match Message::of(control, "a daemon") {
            Ok(Message::Heartbeat { figures: latest }) => figures.set(worker, latest),
            Ok(Message::Finished { figures: last }) => {
                figures.set(worker, last);
                if let Some(ended) = lock(&self.daemons).get_mut(worker) {
                    *ended = true;
                }
                self.changed.notify_all();
            }
            _ => {}
        }
    }

    /// How many daemons have said that their part of the run is over.
    pub(super) fn finished(&self) -> usize {
        lock(&self.daemons).iter().filter(|ended| **ended).count()
    }

    /// Waits until every daemon has finished or is lost, at most for `patience`. `is_lost` says of a worker whether
    /// its connection has ended, after which the daemon cannot say that it has finished. It is asked every [`LOOK`],
    /// so a daemon that is lost during the wait ends it that much later. The wait also ends when `cancel` says so
    /// for the first time: a run that was cancelled before still waits, because its daemons are stopping and are
    /// free for another run only when they have said so.
    pub(super) fn wait(&self, patience: Duration, is_lost: &dyn Fn(usize) -> bool, cancel: &mut Asked<'_>) {
        let (end, was_asked) = (Instant::now() + patience, cancel.is_asked);
        let workers = lock(&self.daemons).len();
        loop {
            let left = end.saturating_duration_since(Instant::now());
            // Not behind the lock: `cancel` is the caller's code, and a thread of the connections needs the lock.
            if left.is_zero() || (!was_asked && cancel.ask()) {
                return;
            }
            // Not behind the lock either: this asks for the lock of a connection, and `Links` holds that lock while it
            // hands over a control that arrived before the run.
            let lost: Vec<bool> = (0..workers).map(is_lost).collect();
            let daemons = lock(&self.daemons);
            if daemons.iter().zip(&lost).all(|(ended, lost)| *ended || *lost) {
                return;
            }
            drop(self.changed.wait_timeout(daemons, LOOK.min(left)));
        }
    }
}
