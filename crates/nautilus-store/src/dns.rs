//! Cached, hedged DNS resolver shared by all remote clients in the process.

use std::collections::HashMap;
use std::hash::{BuildHasher, RandomState};
use std::net::{IpAddr, ToSocketAddrs};
use std::panic::{RefUnwindSafe, UnwindSafe};
use std::pin::pin;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nautilus_core::lock;
use nautilus_core::telemetry::StoreRecorder;
use object_store::client::{DnsError, DnsFuture, DnsResolver};
use tokio::sync::Notify;
use tokio::time::timeout;

/// How long the addresses of a name are used before the name is looked up again.
pub(crate) const KEPT: Duration = Duration::from_secs(30);

/// How old addresses may be and still be given to a connection while their name is looked up again.
const STALE: Duration = Duration::from_secs(300);

/// A lookup that has not answered for this long is given a second one beside it. The resolver of the system waits
/// 5 seconds for an answer that was lost before it asks again, which is all of `CONNECT`.
pub(crate) const AGAIN: Duration = Duration::from_secs(1);

/// The most lookups of one name at a time.
const LOOKUPS: usize = 2;

tokio::task_local! {
    /// The recorder of the store whose request is under way, so that [`Names`] counts a lookup for the store that
    /// started it.
    pub(crate) static ASKING: Option<Arc<StoreRecorder>>;
}

/// The addresses of the names that the clients of a process connect to.
///
/// Every new connection asks for the addresses of its server, and connections open together: the first requests of
/// a run each open one. So one lookup answers all who wait for the name, its answer is used for [`KEPT`], and an
/// older one that is not older than [`STALE`] is still given out while the name is looked up again. Each connection
/// gets the addresses in an order of its own, so that the connections of a process are spread over the addresses of a
/// store.
///
/// A lookup runs on a thread of its own, and nobody waits for that thread: the resolver of the system cannot be
/// interrupted, and it waits 5 seconds for an answer that was lost. That is why a lookup without an answer gets a
/// second one after [`AGAIN`], and why a failed lookup is not kept: the next connection asks again.
#[derive(Clone)]
pub(crate) struct Names(pub(crate) Arc<Hosts>);

pub(crate) struct Hosts {
    pub(crate) known: Mutex<HashMap<String, Host>>,
    /// Told whenever a lookup ends.
    ended: Notify,
    ask: Ask,
    again: Duration,
}

/// Asks the system for the addresses of a name, and waits for them.
type Ask = Box<dyn Fn(&str) -> std::io::Result<Vec<IpAddr>> + Send + Sync>;

/// What is known of one name.
#[derive(Default)]
pub(crate) struct Host {
    /// The last answer and when it came.
    pub(crate) addresses: Option<(Vec<IpAddr>, Instant)>,
    /// Lookups that have not ended, and when the last of them began.
    under_way: usize,
    began: Option<Instant>,
    /// Lookups that have ended, and what the last one said that failed, with its number among them.
    ended: u64,
    failed: Option<(u64, String)>,
}

impl Names {
    pub(crate) fn of_system() -> Names {
        Names::asking(AGAIN, |host| Ok((host, 0).to_socket_addrs()?.map(|address| address.ip()).collect()))
    }

    pub(crate) fn asking(
        again: Duration,
        ask: impl Fn(&str) -> std::io::Result<Vec<IpAddr>> + Send + Sync + 'static,
    ) -> Names {
        Names(Arc::new(Hosts { known: Mutex::default(), ended: Notify::new(), ask: Box::new(ask), again }))
    }

    /// The addresses of `host`, in an order of this call's own. `recorder` is that of the store that asks.
    pub(crate) async fn addresses(
        self,
        host: String,
        recorder: Option<Arc<StoreRecorder>>,
    ) -> std::result::Result<Vec<IpAddr>, DnsError> {
        // How many lookups of this name had ended when this call first looked.
        let mut before = None;
        loop {
            // Registered before looking at `known`, so a lookup ending between the two cannot be missed.
            let mut ended = pin!(self.0.ended.notified());
            ended.as_mut().enable();
            let (starts, wait) = {
                let mut known = lock(&self.0.known);
                let name = known.entry(host.clone()).or_default();
                let age = name.addresses.as_ref().map(|(_, came)| came.elapsed());
                if age.is_some_and(|age| age < KEPT) {
                    return Ok(name.in_new_order());
                }
                // A lookup that this call started or found under way has failed, and no other can still answer.
                if let (Some(before), Some((number, said))) = (before, &name.failed)
                    && *number > before
                    && name.under_way == 0
                {
                    return Err(format!("{host}: {said}").into());
                }
                before.get_or_insert(name.ended);
                let starts = name.under_way == 0 || (name.under_way < LOOKUPS && silent_now(name) >= self.0.again);
                if starts {
                    name.under_way += 1;
                    name.began = Some(Instant::now());
                }
                let wait = match age.is_some_and(|age| age < STALE) {
                    true => Err(name.in_new_order()),
                    // Until a lookup ends, or until the last one has been silent for long enough to get another
                    // beside it. `began` is set, because a lookup is under way.
                    false if name.under_way < LOOKUPS => Ok(Some(self.0.again.saturating_sub(silent_now(name)))),
                    false => Ok(None),
                };
                (starts, wait)
            };
            // Without the lock, which the end of a lookup takes: one that gets no thread ends here.
            if starts {
                self.look_up(&host, recorder.clone());
            }
            match wait {
                Ok(Some(wait)) => drop(timeout(wait, ended).await),
                // Whoever opens the connection gives up after `CONNECT`.
                Ok(None) => ended.await,
                Err(old) => return Ok(old),
            }
        }
    }

    /// Asks the system for `host` on a thread of its own. The name already counts the lookup as under way.
    fn look_up(&self, host: &str, recorder: Option<Arc<StoreRecorder>>) {
        if let Some(recorder) = &recorder {
            recorder.lookups.add(1);
        }
        let no_thread = Err("no thread for the lookup".to_string());
        let mut ending = Ending { hosts: self.0.clone(), host: host.to_string(), found: no_thread };
        let look = move || {
            let start = Instant::now();
            // What stays if `ask` panics.
            ending.found = Err("the lookup panicked".into());
            ending.found = (ending.hosts.ask)(&ending.host).map_err(|error| error.to_string());
            if let Some(recorder) = &recorder {
                recorder.lookup_micros.observe(start.elapsed().as_micros() as u64);
            }
        };
        // Nobody joins it: the resolver of the system cannot be interrupted.
        let _ = std::thread::Builder::new().name("nautilus-lookup".into()).spawn(look);
    }
}

/// How long the last lookup of a name that began has gone on, if one is under way.
fn silent_now(name: &Host) -> Duration {
    name.began.map_or(Duration::ZERO, |began| began.elapsed())
}

impl Host {
    #[cfg(test)]
    pub(crate) fn with_addresses(addresses: Vec<IpAddr>, came: Instant) -> Host {
        Host { addresses: Some((addresses, came)), ..Host::default() }
    }

    /// The addresses in an order of this call's own, those of the family that the system put first before the
    /// others: that is the family for which the system found a route.
    pub(crate) fn in_new_order(&self) -> Vec<IpAddr> {
        let Some((found, _)) = &self.addresses else { return vec![] };
        let mut addresses = found.clone();
        // Every `RandomState` has other keys.
        let random = RandomState::new();
        for last in (1..addresses.len()).rev() {
            addresses.swap(last, random.hash_one(last) as usize % (last + 1));
        }
        let first = found.first().is_some_and(|address| address.is_ipv4());
        addresses.sort_by_key(|address| address.is_ipv4() != first);
        addresses
    }
}

/// The end of one lookup, which is told when this is dropped: also when the lookup panics or gets no thread. A
/// lookup that never ended would count as under way for ever, and its name would not be asked again.
struct Ending {
    hosts: Arc<Hosts>,
    host: String,
    found: std::result::Result<Vec<IpAddr>, String>,
}

impl Drop for Ending {
    fn drop(&mut self) {
        let mut known = lock(&self.hosts.known);
        let name = known.entry(std::mem::take(&mut self.host)).or_default();
        name.under_way = name.under_way.saturating_sub(1);
        name.ended += 1;
        match std::mem::replace(&mut self.found, Ok(vec![])) {
            Ok(found) if !found.is_empty() => name.addresses = Some((found, Instant::now())),
            Ok(_) => name.failed = Some((name.ended, "the name has no address".into())),
            Err(said) => name.failed = Some((name.ended, said)),
        }
        drop(known);
        self.hosts.ended.notify_waiters();
    }
}

impl DnsResolver for Names {
    fn resolve(&self, host: &str) -> DnsFuture {
        // Read now, while the request that opens the connection is being polled: the connection may be finished
        // later by a task that belongs to no request.
        let recorder = ASKING.try_with(Clone::clone).ok().flatten();
        // A connection asks once, and only a connection asks.
        if let Some(recorder) = &recorder {
            recorder.connections.add(1);
        }
        Box::pin(self.clone().addresses(host.to_string(), recorder))
    }
}

impl std::fmt::Debug for Names {
    fn fmt(&self, to: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        to.write_str("Names")
    }
}

// `DnsResolver` asks for both. A panic in `ask` leaves nothing half done: `Ending` tells the end of that lookup.
impl UnwindSafe for Names {}
impl RefUnwindSafe for Names {}
