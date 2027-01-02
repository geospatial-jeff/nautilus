//! Sparse peer mesh establishment for a worker daemon: dialing higher needed peers and accepting lower needed peers.

use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::mpsc::{Sender, channel};
use std::thread::Builder;
use std::time::{Duration, Instant};

use nautilus_core::Error;
use nautilus_net::{Connection, Listener};

use crate::LOOK;
use crate::connections::GLANCE;
use crate::peers::{self, Arrival, Target};
use crate::protocol::{Job, Message};

use super::Shared;
use super::session::Halt;

/// How long a peer connection may take to identify itself with [`Message::Peer`].
const PEER_PATIENCE: Duration = Duration::from_secs(10);

/// Establishes one connection to each worker in `needed_peers` (excluding process 0 and `job.process`).
/// Higher-numbered peers are dialed; lower-numbered peers are accepted on the data listener.
/// `must_halt` is polled every [`LOOK`], and its answer ends this cleanly.
pub(super) fn connect(
    shared: &Shared,
    job: &Job,
    needed_peers: &[usize],
    must_halt: &mut dyn FnMut() -> Option<Halt>,
) -> std::result::Result<Vec<(usize, Connection)>, Halt> {
    if needed_peers.is_empty() {
        return Ok(vec![]);
    }
    let (arrive, arrivals) = channel();
    let mut lower = vec![];
    for &process in needed_peers {
        if process > job.process {
            let (name, address) = (job.names[process].clone(), job.roster[process - 1].clone());
            let target = Target { process, name, address };
            peers::dial(&shared.net, &job.run, job.process, target, &arrive);
        } else if process < job.process && process > 0 {
            lower.push(process);
        }
    }
    let abandoned = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let abandoned = &abandoned;
        if lower.is_empty() {
            drop(arrive);
        } else {
            let gathering = move || gather(&shared.data, &job.run, lower, abandoned, &arrive);
            Builder::new().name("nautilus-gather".into()).spawn_scoped(scope, gathering).map_err(Error::from)?;
        }
        let connected = peers::arrived(needed_peers.len(), &arrivals, must_halt);
        abandoned.store(true, SeqCst);
        connected
    })
}

/// Accepts connections from the lower-numbered peers in `missing` on the data listener.
fn gather(data: &Listener, run: &str, mut missing: Vec<usize>, abandoned: &AtomicBool, arrive: &Sender<Arrival>) {
    let mut silent: Vec<(Connection, Instant)> = vec![];
    while !missing.is_empty() && !abandoned.load(SeqCst) {
        match data.accept(if silent.is_empty() { LOOK } else { 5 * GLANCE }) {
            Ok(Some(connection)) => silent.push((connection, Instant::now())),
            Ok(None) => {}
            Err(error) => {
                let process = missing[0];
                let _ = arrive.send(Arrival { process, connection: Err(error) });
                return;
            }
        }
        for (connection, since) in std::mem::take(&mut silent) {
            match connection.receive(GLANCE) {
                Ok(None) if since.elapsed() < PEER_PATIENCE => silent.push((connection, since)),
                Ok(Some(control)) => {
                    let Ok(Message::Peer { run: theirs, process, cache: false }) =
                        Message::of(&control, connection.peer())
                    else {
                        continue;
                    };
                    if theirs == run
                        && let Some(at) = missing.iter().position(|&lower| lower == process)
                    {
                        missing.swap_remove(at);
                        let _ = arrive.send(Arrival { process, connection: Ok(connection) });
                    }
                }
                _ => {}
            }
        }
    }
}
