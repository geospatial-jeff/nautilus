//! Peer mesh establishment for a worker daemon: dialing higher daemons, accepting lower daemons, and pairing
//! incoming caller cache connections.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::mpsc::{Sender, channel};
use std::thread::Builder;
use std::time::{Duration, Instant};

use nautilus_core::{Error, lock};
use nautilus_net::{Connection, Listener};

use crate::LOOK;
use crate::connections::GLANCE;
use crate::peers::{self, Arrival, Target, Use};
use crate::protocol::{Job, Message};

use super::Shared;
use super::session::Halt;

/// How long a connection may take to say which process it is from, and how long one of a caller's cache waits for the
/// job of its run.
const PEER_PATIENCE: Duration = Duration::from_secs(10);

/// The connections that callers have dialed for their caches. They come in where callers do, each on a thread of its
/// own, and may be there before the job that they belong to.
#[derive(Default)]
pub(super) struct Visitors {
    /// Each with the name of its run and the time when it came.
    waiting: Vec<(String, Connection, Instant)>,
    /// The run whose job waits for its connection now.
    expected: Option<(String, Sender<Arrival>)>,
}

impl Visitors {
    pub(super) fn came(&mut self, run: String, connection: Connection) {
        if self.expected.as_ref().is_some_and(|(expected, _)| *expected == run) {
            if let Some((_, arrive)) = self.expected.take() {
                drop(arrive.send(of_the_caller(connection)));
            }
            return;
        }
        // Those of runs that never sent their job.
        self.waiting.retain(|(_, _, since)| since.elapsed() < PEER_PATIENCE);
        if self.waiting.len() < 64 {
            self.waiting.push((run, connection, Instant::now()));
        }
    }

    /// Sends the connection of `run` to `arrive`, now or when it comes.
    fn expect(&mut self, run: &str, arrive: Sender<Arrival>) {
        match self.waiting.iter().position(|(theirs, _, _)| theirs == run) {
            Some(at) => drop(arrive.send(of_the_caller(self.waiting.swap_remove(at).1))),
            None => self.expected = Some((run.to_string(), arrive)),
        }
    }
}

fn of_the_caller(connection: Connection) -> Arrival {
    Arrival { process: 0, used_for: Use::Cache, connection: Ok(connection) }
}

/// Makes the connections of the job that are still missing: two to every other daemon, and that of the caller's cache.
/// `must_halt` is asked a few times a second, and its answer ends this.
pub(super) fn connect(
    shared: &Shared,
    job: &Job,
    must_halt: &mut dyn FnMut() -> Option<Halt>,
) -> std::result::Result<Vec<(usize, Use, Connection)>, Halt> {
    struct ClearExpected<'a>(&'a Mutex<Visitors>);
    impl Drop for ClearExpected<'_> {
        fn drop(&mut self) {
            lock(self.0).expected = None;
        }
    }
    let (arrive, arrivals) = channel();
    lock(&shared.visitors).expect(&job.run, arrive.clone());
    let _clear = ClearExpected(&shared.visitors);
    for process in job.process + 1..job.names.len() {
        for used_for in [Use::Run, Use::Cache] {
            let (name, address) = (job.names[process].clone(), job.roster[process - 1].clone());
            let target = Target { process, name, address, used_for };
            peers::dial(&shared.net, &job.run, job.process, target, &arrive);
        }
    }
    let abandoned = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let abandoned = &abandoned;
        let lower: Vec<_> = (1..job.process).flat_map(|lower| [(lower, Use::Run), (lower, Use::Cache)]).collect();
        if lower.is_empty() {
            drop(arrive);
        } else {
            let gathering = move || gather(&shared.data, &job.run, lower, abandoned, &arrive);
            // Without the thread the lower daemons would never arrive.
            Builder::new().name("nautilus-gather".into()).spawn_scoped(scope, gathering).map_err(Error::from)?;
        }
        let connected = peers::arrived(2 * (job.names.len() - 2) + 1, &arrivals, must_halt);
        // Also after a success, when the gathering has ended by itself.
        abandoned.store(true, SeqCst);
        connected
    })
}

/// Takes from the data listener the connections `missing` of the daemons that come before this one in the job and dial
/// it, and sends each to `arrive`. Ends when all have come or the job is `abandoned`.
///
/// A connection counts when its first control is the [`Message::Peer`] of this run and it is one that is still
/// missing. Every other is dropped without a word: it is left from a job that was given up, or it is no daemon.
///
/// It waits for the lower daemons without a limit of time. A daemon that cannot dial tells the caller, the caller's
/// run fails, and the job is abandoned.
fn gather(
    data: &Listener,
    run: &str,
    mut missing: Vec<(usize, Use)>,
    abandoned: &AtomicBool,
    arrive: &Sender<Arrival>,
) {
    // Those that have connected and not said who they are, each with the time when it connected.
    let mut silent: Vec<(Connection, Instant)> = vec![];
    while !missing.is_empty() && !abandoned.load(SeqCst) {
        // Shortly if a connection is about to say who it is, so that the start of a run does not wait for a look.
        match data.accept(if silent.is_empty() { LOOK } else { 5 * GLANCE }) {
            Ok(Some(connection)) => silent.push((connection, Instant::now())),
            Ok(None) => {}
            Err(error) => {
                let (process, used_for) = missing[0];
                let _ = arrive.send(Arrival { process, used_for, connection: Err(error) });
                return;
            }
        }
        for (connection, since) in std::mem::take(&mut silent) {
            match connection.receive(GLANCE) {
                Ok(None) if since.elapsed() < PEER_PATIENCE => silent.push((connection, since)),
                Ok(Some(control)) => {
                    let Ok(Message::Peer { run: theirs, process, cache }) = Message::of(&control, connection.peer())
                    else {
                        continue;
                    };
                    let used_for = if cache { Use::Cache } else { Use::Run };
                    let at = missing.iter().position(|lower| *lower == (process, used_for));
                    if let Some(at) = at.filter(|_| theirs == run) {
                        missing.swap_remove(at);
                        let _ = arrive.send(Arrival { process, used_for, connection: Ok(connection) });
                    }
                }
                // Closed, broken, or silent for too long.
                _ => {}
            }
        }
    }
}
