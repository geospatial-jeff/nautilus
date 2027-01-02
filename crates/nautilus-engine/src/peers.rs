//! How the processes of a run connect to each other, and how their caches multiplex over the existing connections.
//!
//! Each pair of connected processes shares a single TCP connection: cache messages travel as `"cache:"`-prefixed
//! [`Control`] frames intercepted by [`Connection::set_control_tap`], avoiding a second full-mesh clique of TCP
//! sockets and reader threads. Only worker pairs that actually exchange merger states connect to each other.
//!
//! The lower of two worker processes dials the other's data listener.

use std::sync::Arc;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::thread::Builder;

use bytes::Bytes;
use nautilus_cache::{Cache, Kept, Peers};
use nautilus_core::{Error, Result};
use nautilus_net::{Connection, Control, ControlSender, Net};
use nautilus_store::Store;

use crate::LOOK;
use crate::caller::DIAL_PATIENCE;
use crate::connections::Connections;
use crate::protocol::Message;

/// Prefix distinguishing multiplexed cache controls from engine protocol messages on a shared connection.
pub(crate) const CACHE_PREFIX: &str = "cache:";

/// A connection as it is made, or why there is none.
pub(crate) struct Arrival {
    /// The process at the other end.
    pub(crate) process: usize,
    pub(crate) connection: Result<Connection>,
}

/// A process to dial.
pub(crate) struct Target {
    pub(crate) process: usize,
    /// What it is called in messages.
    pub(crate) name: String,
    pub(crate) address: (String, u16),
}

/// Dials a process on a thread of its own, says that this is process `from` of `run`, and sends the connection to
/// `arrive`.
pub(crate) fn dial(net: &Arc<Net>, run: &str, from: usize, target: Target, arrive: &Sender<Arrival>) {
    let Target { process, name, address: (host, port) } = target;
    let (net, tell) = (net.clone(), arrive.clone());
    let peer = Message::Peer { run: run.to_string(), process: from, cache: false }.control();
    let dial = move || {
        let connection = net.dial(&host, port, DIAL_PATIENCE);
        let connection = connection.and_then(|connection| connection.send(&peer).map(|()| connection));
        let _ = tell.send(Arrival { process, connection: connection.map_err(|error| error.at(name)) });
    };
    if let Err(error) = Builder::new().name("nautilus-dial".into()).spawn(dial) {
        let _ = arrive.send(Arrival { process, connection: Err(error.into()) });
    }
}

/// Waits until `count` distinct peer connections have arrived. `must_halt` is asked every [`LOOK`], and its answer
/// ends this.
pub(crate) fn arrived<E: From<Error>>(
    count: usize,
    arrivals: &Receiver<Arrival>,
    must_halt: &mut dyn FnMut() -> Option<E>,
) -> std::result::Result<Vec<(usize, Connection)>, E> {
    let mut connections: Vec<(usize, Connection)> = vec![];
    while connections.len() < count {
        match arrivals.recv_timeout(LOOK) {
            Ok(Arrival { process, connection }) => {
                let conn = connection?;
                if !connections.iter().any(|(p, _)| *p == process) {
                    connections.push((process, conn));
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

/// Multiplexes `Cache` peer messages over the existing run connections via `"cache:"` control taps.
/// Dropping this removes the taps without closing the underlying run connections.
pub(crate) struct CacheLinks {
    senders: Vec<Option<ControlSender>>,
}

impl CacheLinks {
    /// Starts a shared cache for `process` of a `processes`-process run, attaching `"cache:"` control taps onto all
    /// currently established peer connections in `connections`.
    pub(crate) fn start(
        store: Store,
        kept: Arc<Kept>,
        process: usize,
        processes: usize,
        connections: &Connections,
    ) -> Result<(Cache, CacheLinks)> {
        let mut senders: Vec<Option<ControlSender>> = vec![None; processes];
        for other in connections.others() {
            if let Ok(conn) = connections.get(other) {
                senders[other] = Some(conn.control_sender());
            }
        }
        let way = Way { senders: senders.clone() };
        let cache = Cache::shared(store, kept, process, processes, Box::new(way));
        for other in connections.others() {
            let Ok(conn) = connections.get(other) else { continue };
            let cache_in = cache.clone();
            let cache_end = cache.clone();
            conn.set_control_tap(
                CACHE_PREFIX,
                Arc::new(move |control: Control| {
                    if let Some(text) = control.text.strip_prefix(CACHE_PREFIX) {
                        let _ = cache_in.heard(other, text, control.bytes);
                    }
                }),
                Arc::new(move || cache_end.lost(other)),
            );
        }
        Ok((cache, CacheLinks { senders }))
    }
}

impl Drop for CacheLinks {
    fn drop(&mut self) {
        for sender in self.senders.iter().flatten() {
            sender.clear_tap();
        }
    }
}

/// The way out of a cache over multiplexed control senders.
struct Way {
    senders: Vec<Option<ControlSender>>,
}

impl Peers for Way {
    fn post(&self, process: usize, text: String, bytes: Bytes, held: Box<dyn Send>) -> Result<()> {
        let sender = self.senders.get(process).and_then(Option::as_ref);
        let sender = sender.ok_or_else(|| Error::internal(format!("no cache link to process {process}")))?;
        sender.post_held(Control { text: format!("{CACHE_PREFIX}{text}"), bytes }, held)
    }

    fn has(&self, process: usize) -> bool {
        self.senders.get(process).is_some_and(Option::is_some)
    }
}
