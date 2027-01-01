//! How the processes of a run connect to each other, and the connections on which their caches ask each other.
//!
//! Two processes have two connections: one for the run and one for their caches. The caches ask each other for headers
//! while the processes plan, when nobody reads the connection of the run but to see whether it has ended.
//!
//! The lower of two processes dials. A daemon is dialed on its data listener, except by the calling process, which
//! dials the address that it was given: only that one is sure to be reachable from where the user is.

use std::sync::Arc;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::thread::{Builder, JoinHandle};

use bytes::Bytes;
use nautilus_cache::{Cache, Kept, Peers};
use nautilus_core::{Error, Result};
use nautilus_net::{Connection, Control, Net};
use nautilus_store::Store;

use crate::LOOK;
use crate::caller::DIAL_PATIENCE;
use crate::protocol::Message;

/// What a connection between two processes is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Use {
    Run,
    Cache,
}

/// A connection as it is made, or why there is none.
pub(crate) struct Arrival {
    /// The process at the other end.
    pub(crate) process: usize,
    pub(crate) used_for: Use,
    pub(crate) connection: Result<Connection>,
}

/// A process to dial.
pub(crate) struct Target {
    pub(crate) process: usize,
    /// What it is called in messages.
    pub(crate) name: String,
    pub(crate) address: (String, u16),
    pub(crate) used_for: Use,
}

/// Dials a process on a thread of its own, says that this is process `from` of `run`, and sends the connection to
/// `arrive`.
///
/// The thread is left to itself: if the run was given up meanwhile, it ends when its dial is over and its `Peer` is
/// sent, and closes what it dialed. [`Net::dial`] returns within [`DIAL_PATIENCE`] and 20 seconds, and
/// [`Connection::send`] within a minute of the last byte that the connection took.
pub(crate) fn dial(net: &Arc<Net>, run: &str, from: usize, target: Target, arrive: &Sender<Arrival>) {
    let Target { process, name, address: (host, port), used_for } = target;
    let (net, tell) = (net.clone(), arrive.clone());
    let peer = Message::Peer { run: run.to_string(), process: from, cache: used_for == Use::Cache }.control();
    let dial = move || {
        let connection = net.dial(&host, port, DIAL_PATIENCE);
        let connection = connection.and_then(|connection| connection.send(&peer).map(|()| connection));
        let _ = tell.send(Arrival { process, used_for, connection: connection.map_err(|error| error.at(name)) });
    };
    if let Err(error) = Builder::new().name("nautilus-dial".into()).spawn(dial) {
        let _ = arrive.send(Arrival { process, used_for, connection: Err(error.into()) });
    }
}

/// Waits until `count` distinct `(process, used_for)` connections have arrived. `must_halt` is asked every [`LOOK`],
/// and its answer ends this.
pub(crate) fn arrived<E: From<Error>>(
    count: usize,
    arrivals: &Receiver<Arrival>,
    must_halt: &mut dyn FnMut() -> Option<E>,
) -> std::result::Result<Vec<(usize, Use, Connection)>, E> {
    let mut connections: Vec<(usize, Use, Connection)> = vec![];
    while connections.len() < count {
        match arrivals.recv_timeout(LOOK) {
            Ok(Arrival { process, used_for, connection }) => {
                let conn = connection?;
                if !connections.iter().any(|(p, u, _)| *p == process && *u == used_for) {
                    connections.push((process, used_for, conn));
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                if let Some(halt) = must_halt() {
                    return Err(halt);
                }
            }
            Err(RecvTimeoutError::Disconnected) => {
                return Err(Error::internal("the connections to the other processes ended without a word").into());
            }
        }
    }
    Ok(connections)
}

/// The connections of a cache, one per other process, each with a thread that takes in what the cache there says.
/// Dropping this closes them and waits for the threads.
pub(crate) struct CacheLinks {
    connections: Arc<Vec<Option<Connection>>>,
    readers: Vec<JoinHandle<()>>,
}

impl CacheLinks {
    /// The cache of process `process` and its connections, which have one entry per process and none at its own place.
    pub(crate) fn start(
        store: Store,
        kept: Arc<Kept>,
        process: usize,
        connections: Vec<Option<Connection>>,
    ) -> Result<(Cache, CacheLinks)> {
        let connections = Arc::new(connections);
        let way = Way { connections: connections.clone() };
        let cache = Cache::shared(store, kept, process, connections.len(), Box::new(way));
        let mut links = CacheLinks { connections, readers: vec![] };
        for other in (0..links.connections.len()).filter(|&other| links.connections[other].is_some()) {
            let (cache, connections) = (cache.clone(), links.connections.clone());
            let read = move || {
                if let Some(connection) = &connections[other] {
                    listen(&cache, other, connection);
                }
            };
            links.readers.push(Builder::new().name("nautilus-cache".into()).spawn(read)?);
        }
        Ok((cache, links))
    }
}

impl Drop for CacheLinks {
    fn drop(&mut self) {
        self.connections.iter().flatten().for_each(Connection::close);
        for reader in self.readers.drain(..) {
            // One that panicked has ended too.
            let _ = reader.join();
        }
    }
}

/// Takes in what the cache of process `from` says, until the connection ends.
fn listen(cache: &Cache, from: usize, connection: &Connection) {
    while let Ok(said) = connection.receive(LOOK) {
        let Some(Control { text, bytes }) = said else { continue };
        if cache.heard(from, &text, bytes).is_err() {
            break;
        }
    }
    connection.close();
    cache.lost(from);
}

/// The way out of a cache.
struct Way {
    connections: Arc<Vec<Option<Connection>>>,
}

impl Peers for Way {
    fn post(&self, process: usize, text: String, bytes: Bytes, held: Box<dyn Send>) -> Result<()> {
        let connection = self.connections.get(process).and_then(Option::as_ref);
        let connection = connection.ok_or_else(|| Error::internal(format!("no cache of process {process}")))?;
        connection.post_held(Control { text, bytes }, held)
    }
}
