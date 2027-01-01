// Owner: package 5 (GeoTIFF and fetching).
//! Byte ranges from HTTP servers, S3 buckets and local files.
//!
//! What is remote is read with [`Store::start`], which never waits: `done` gets each read on an io thread as soon as
//! its bytes are there, while others of the same request still arrive. The cache of the process
//! (`nautilus_cache`) is what calls it, for headers and for chunks alike, and all of them share the limit on open
//! requests.
//!
//! **A store tells versions of an object apart by its `ETag`.** It gives the version with every read and every listed
//! object, and a read that names the version it expects fails if the object has been replaced. A server that sends no
//! `ETag` has objects without a version.
//!
//! Reads that touch are joined into one request: requests, not bytes, are what a distant store is slow at. The answer
//! is taken apart while it arrives, and each read gets a buffer of its own size, unless one piece holds all of it.
//!
//! Local files are read by [`Store::read_local`] on the thread that calls it, and no io thread is started for them.
//!
//! **What a process keeps between its runs is in [`Shared`],** which the first remote read of the process makes and
//! nothing ends: `DESIGN.md`, "Reading from a distant store", says what it holds and why. Its threads are two io
//! threads, up to [`BLOCKING_THREADS`] for what blocks, and one for each lookup of a name that is under way. Dropping
//! a store waits for its own requests to end, for [`CLOSING`] at most, and never for a connection or a lookup that
//! they began.
//!
//! **A connection that no request uses is kept for [`IDLE`]** and then closed; how many are kept has no limit, so a
//! process holds as many as it had requests open together in that time. Opening one may take [`CONNECT`]: the
//! lookup of the name by [`Names`], the TCP handshake and the TLS handshake. [`options`] has every setting of a
//! client that this file relies on.
//!
//! **A store is listed and closed on a thread that belongs to no tokio runtime,** because both wait for the io
//! threads. `done` of [`Store::start`] runs on an io thread, so it must do neither.
//!
//! **A request that fails for a reason that can pass is sent again,** for the bytes that have not arrived, or for all of
//! them if it is for a whole object, whose size the store does not know: a server error or a call to slow down (5xx,
//! 408, 429), a connection that fails or ends before the answer is complete, and an answer that brings nothing for
//! `PATIENCE`. The waits between the attempts double, and after `ATTEMPTS` the last failure is the error. Any other
//! refusal, such as 403 or 404, is an error at once. This is done here and not by `object_store`, because its own
//! attempts do not cover a stalled answer, nor one that is cut and has no `ETag`.
//!
//! `http://`, `https://`, `s3://` and local files can be read. Local folders and `s3://` addresses can be listed; an
//! HTTP server has no listing. Other addresses are refused by name.
//!
//! **A bucket is reached as the `AWS_` variables of the process say** when the store first names it, and a store that
//! finds them changed makes a client of its own. An error of a bucket gives the status, the code and the message of
//! the answer and not its body, in which a store may repeat what it was sent: Amazon S3 answers a wrong signature
//! with the signed headers, and a session token is one of them.
//!
//! A store records every request in the [`StoreRecorder`] that it was made with, if it was made with one: here is the
//! one place that sends requests, so nobody else has to count them.

mod spill;

use std::collections::HashMap;
use std::ffi::OsString;
use std::fs::File;
use std::future::poll_fn;
use std::hash::{BuildHasher, DefaultHasher, Hash, Hasher, RandomState};
use std::net::{IpAddr, ToSocketAddrs};
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::panic::{RefUnwindSafe, UnwindSafe};
use std::path::Path;
use std::pin::pin;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::task::Poll;
use std::time::{Duration, Instant};

use bytes::Bytes;
use futures::future::try_join_all;
use futures::stream::StreamExt;
use nautilus_core::telemetry::{StoreRecorder, Tier};
use nautilus_core::{Error, ReadRange, Result};
use object_store::aws::{AmazonS3, AmazonS3Builder};
use object_store::client::{DnsError, DnsFuture, DnsResolver, HttpError, HttpErrorKind};
use object_store::http::HttpBuilder;
use object_store::list::{PaginatedListOptions, PaginatedListResult, PaginatedListStore};
use object_store::path::Path as Key;
use object_store::{ClientOptions, GetOptions, GetRange, ObjectStore, RetryConfig, RetryError};
use tokio::runtime::{Handle, Runtime};
use tokio::sync::{Notify, Semaphore, SemaphorePermit};
use tokio::time::{sleep, timeout};

pub use spill::spill;

/// Two ranges of an object with at most this many bytes between them are one request. The tiles of a cloud-optimized
/// GeoTIFF have 8 bytes between them. Whoever joins blocks to a split so that they are one request uses the same number.
pub const JOIN_GAP: u64 = 4096;
const IO_THREADS: usize = 2;
/// The most threads on which the io runtime runs what blocks. Only a bucket whose credentials are a token in a file
/// uses one, to read that file.
const BLOCKING_THREADS: usize = 4;

/// How long an open request may bring nothing, neither the head of the answer nor more of its body. Object stores
/// answer within a second, or within a few if they are busy.
const PATIENCE: Duration = Duration::from_secs(20);

/// How often a request is sent before it counts as failed. With [`FIRST_WAIT`] doubled each time and each wait
/// shortened by up to half, a server has between 6 and 13 seconds to recover, and more if it stalls.
const ATTEMPTS: u32 = 8;
const FIRST_WAIT: Duration = Duration::from_millis(100);

/// How long opening a connection may take. A request that needs the connection has failed then, and is sent again.
const CONNECT: Duration = Duration::from_secs(5);

/// How long a connection that no request uses is kept. Amazon S3 closes one after 25 to 30 seconds (measured from
/// us-east-2 on 2026-12-31), and a request that is sent at that moment fails and is sent again. So this process
/// closes the connection first.
const IDLE: Duration = Duration::from_secs(20);

/// How long the addresses of a name are used before the name is looked up again.
const KEPT: Duration = Duration::from_secs(30);

/// How old addresses may be and still be given to a connection while their name is looked up again.
const STALE: Duration = Duration::from_secs(300);

/// A lookup that has not answered for this long is given a second one beside it. The resolver of the system waits
/// 5 seconds for an answer that was lost before it asks again, which is all of [`CONNECT`].
const AGAIN: Duration = Duration::from_secs(1);

/// The most clients of servers or of buckets that a process keeps while no store uses them.
const CLIENTS: usize = 64;

/// How long dropping a store waits for its open requests to end. They end at their next step on an io thread.
const CLOSING: Duration = Duration::from_secs(1);

/// What one open request takes in buffers of the connection. Measured with 96 requests of 6 to 12 MB.
pub const BYTES_PER_REQUEST: u64 = 1_500_000;

tokio::task_local! {
    /// The recorder of the store whose request is under way, so that [`Names`] counts a lookup for the store that
    /// started it.
    static ASKING: Option<Arc<StoreRecorder>>;
}

/// The bytes of a read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Loaded {
    /// All that the object has of what was asked for.
    pub bytes: Bytes,
    /// The version of the object that they are of, if the server says it.
    pub version: Option<Arc<str>>,
}

/// An object that [`Store::list`] has found.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Listed {
    /// Its whole address.
    pub name: String,
    /// Its size in bytes.
    pub size: u64,
    /// As [`Loaded::version`]. A local file has none.
    pub version: Option<Arc<str>>,
}

/// See the crate's documentation. Dropping it closes it.
pub struct Store {
    remote: Arc<Remote>,
}

struct Remote {
    slots: Semaphore,
    /// That of the process, from the first remote read of this store on.
    shared: OnceLock<Arc<Shared>>,
    /// The clients this store has used, by server and by bucket: one stays the same for the whole run, whatever
    /// becomes of the variables meanwhile.
    servers: Mutex<HashMap<String, Arc<dyn ObjectStore>>>,
    buckets: Mutex<HashMap<String, Arc<AmazonS3>>>,
    patience: Duration,
    first_wait: Duration,
    is_stopped: AtomicBool,
    stop: Notify,
    /// Set when the store is closed, for the requests of [`Store::start`] that are open then.
    is_closed: AtomicBool,
    closed: Notify,
    /// How many requests of [`Store::start`] have not ended.
    open: Mutex<usize>,
    none_open: Condvar,
    recorder: Option<Arc<StoreRecorder>>,
}

/// What a process keeps for all its stores, as long as it lives. `DESIGN.md`, "Reading from a distant store", has
/// why.
///
/// A client never outlives `io`: the connections of a client are tasks of the runtime on which they were opened, and
/// they end with it.
struct Shared {
    /// The process that made this. A child that `fork` made has it too, and none of its threads.
    process: u32,
    /// `None` only while this is dropped.
    io: Option<Runtime>,
    names: Names,
    /// One per HTTP server and [`environment`].
    servers: Mutex<HashMap<(String, u64), Arc<dyn ObjectStore>>>,
    /// One per S3 bucket and [`environment`].
    buckets: Mutex<HashMap<(String, u64), Arc<AmazonS3>>>,
}

static SHARED: Mutex<Option<Arc<Shared>>> = Mutex::new(None);

impl Shared {
    /// That of this process, made at the first call.
    fn of_process() -> Result<Arc<Shared>> {
        let mut kept = lock(&SHARED);
        let process = std::process::id();
        if let Some(shared) = &*kept
            && shared.process == process
        {
            return Ok(shared.clone());
        }
        let made = Arc::new(Shared::new(Names::of_system())?);
        // Only after a fork is there an older one. Its threads are in the parent, and dropping its runtime would wait
        // for them for ever.
        if let Some(of_parent) = kept.replace(made.clone()) {
            std::mem::forget(of_parent);
        }
        Ok(made)
    }

    fn new(names: Names) -> Result<Shared> {
        let io = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(IO_THREADS)
            .max_blocking_threads(BLOCKING_THREADS)
            .thread_name("nautilus-io")
            .enable_all()
            .build()?;
        let (servers, buckets) = (Mutex::default(), Mutex::default());
        Ok(Shared { process: std::process::id(), io: Some(io), names, servers, buckets })
    }

    fn io(&self) -> Result<&Runtime> {
        self.io.as_ref().ok_or_else(|| Error::internal("no io threads"))
    }

    /// The client of an HTTP server, as `scheme://host`.
    fn server(&self, server: &str) -> Result<Arc<dyn ObjectStore>> {
        let mut servers = lock(&self.servers);
        let key = (server.to_string(), environment());
        if let Some(client) = servers.get(&key) {
            return Ok(client.clone());
        }
        let client = HttpBuilder::new().with_url(server).with_client_options(options(&self.names)).with_retry(once());
        let client: Arc<dyn ObjectStore> = Arc::new(client.build().map_err(|e| Error::io(format!("{server}: {e}")))?);
        make_room(&mut servers);
        servers.insert(key, client.clone());
        Ok(client)
    }

    /// The client of a bucket, made from the `AWS_` variables as they are now.
    fn bucket(&self, name: &str) -> Result<Arc<AmazonS3>> {
        let mut buckets = lock(&self.buckets);
        let key = (name.to_string(), environment());
        if let Some(client) = buckets.get(&key) {
            return Ok(client.clone());
        }
        // After `from_env`, so that these hold whatever the variables say of the client: a bucket is asked as a server
        // is, and whether it is reached over HTTP is what the endpoint says.
        let client = AmazonS3Builder::from_env()
            .with_bucket_name(name)
            .with_client_options(options(&self.names))
            .with_retry(once());
        let client = Arc::new(client.build().map_err(|e| Error::invalid(format!("s3://{name}: {e}")))?);
        make_room(&mut buckets);
        buckets.insert(key, client.clone());
        Ok(client)
    }
}

/// Before a client is kept: if [`CLIENTS`] are kept already, those go that no store and no request holds. Their
/// connections are closed with them.
fn make_room<K, C: ?Sized>(clients: &mut HashMap<K, Arc<C>>) {
    if clients.len() >= CLIENTS {
        clients.retain(|_, client| Arc::strong_count(client) > 1);
    }
}

/// A number that is another one when a variable has changed that a client reads only when it is made: the `AWS_`
/// variables of a bucket, and for every client those of proxies and of the certificates of the system.
fn environment() -> u64 {
    digest(std::env::vars_os())
}

/// [`environment`] of these variables.
fn digest(variables: impl Iterator<Item = (OsString, OsString)>) -> u64 {
    let is_read = |name: &str| {
        // Those of proxies are read in both cases.
        let name = name.to_ascii_uppercase();
        name.starts_with("AWS_") || name.ends_with("_PROXY") || name.starts_with("SSL_CERT_")
    };
    let mut read: Vec<_> = variables.filter(|(name, _)| name.to_str().is_some_and(is_read)).collect();
    read.sort();
    let mut digest = DefaultHasher::new();
    read.hash(&mut digest);
    digest.finish()
}

/// A lock whose holder can leave nothing half done, so one that panicked has not spoiled what it guards.
fn lock<T>(of: &Mutex<T>) -> MutexGuard<'_, T> {
    of.lock().unwrap_or_else(PoisonError::into_inner)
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
struct Names(Arc<Hosts>);

struct Hosts {
    known: Mutex<HashMap<String, Host>>,
    /// Told whenever a lookup ends.
    ended: Notify,
    ask: Ask,
    again: Duration,
}

/// Asks the system for the addresses of a name, and waits for them.
type Ask = Box<dyn Fn(&str) -> std::io::Result<Vec<IpAddr>> + Send + Sync>;

/// What is known of one name.
#[derive(Default)]
struct Host {
    /// The last answer and when it came.
    addresses: Option<(Vec<IpAddr>, Instant)>,
    /// Lookups that have not ended, and when the last of them began.
    under_way: usize,
    began: Option<Instant>,
    /// Lookups that have ended, and what the last one said that failed, with its number among them.
    ended: u64,
    failed: Option<(u64, String)>,
}

/// The most lookups of one name at a time.
const LOOKUPS: usize = 2;

impl Names {
    fn of_system() -> Names {
        Names::asking(AGAIN, |host| Ok((host, 0).to_socket_addrs()?.map(|address| address.ip()).collect()))
    }

    fn asking(again: Duration, ask: impl Fn(&str) -> std::io::Result<Vec<IpAddr>> + Send + Sync + 'static) -> Names {
        Names(Arc::new(Hosts { known: Mutex::default(), ended: Notify::new(), ask: Box::new(ask), again }))
    }

    /// The addresses of `host`, in an order of this call's own. `recorder` is that of the store that asks.
    async fn addresses(
        self,
        host: String,
        recorder: Option<Arc<StoreRecorder>>,
    ) -> std::result::Result<Vec<IpAddr>, DnsError> {
        // How many lookups of this name had ended when this call first looked.
        let mut before = None;
        loop {
            // Made before the look at the name, so that a lookup that ends between the two is not missed.
            let ended = pin!(self.0.ended.notified());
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
    /// The addresses in an order of this call's own, those of the family that the system put first before the
    /// others: that is the family for which the system found a route.
    fn in_new_order(&self) -> Vec<IpAddr> {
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

impl Drop for Shared {
    fn drop(&mut self) {
        // Not by dropping the runtime, which waits for its threads and so cannot be done on one of them. That of the
        // process is never dropped; this is for the ones that tests make.
        if let Some(io) = self.io.take() {
            io.shutdown_background();
        }
    }
}

/// One request and which of the caller's reads it answers.
struct Joined {
    object: Arc<str>,
    range: Option<Range<u64>>,
    answers: Vec<usize>,
}

/// The reads of one request while its answer arrives.
struct Arriving<'a> {
    reads: &'a [ReadRange],
    /// The reads that are not complete, each with what is there of it.
    open: Vec<(usize, Vec<u8>)>,
    /// Where the next byte of the answer lies in the object.
    at: u64,
}

impl<'a> Arriving<'a> {
    fn new(request: &Joined, reads: &'a [ReadRange]) -> Self {
        let open = request.answers.iter().map(|&read| (read, vec![])).collect();
        Arriving { reads, open, at: request.range.as_ref().map_or(0, |range| range.start) }
    }

    /// Takes the next piece of the answer and calls `take` with each read that it completes.
    fn add(&mut self, piece: &Bytes, mut take: impl FnMut(usize, Bytes)) {
        let (start, end) = (self.at, self.at + piece.len() as u64);
        self.at = end;
        self.open.retain_mut(|(read, there)| {
            // The end of a whole object is known when nothing more comes.
            let range = self.reads[*read].range.clone().unwrap_or(0..u64::MAX);
            let part = range.start.max(start)..range.end.min(end);
            if part.is_empty() {
                return true;
            }
            let part = (part.start - start) as usize..(part.end - start) as usize;
            if there.is_empty() && part.len() as u64 == range.end - range.start {
                take(*read, piece.slice(part));
                return false;
            }
            if there.is_empty() {
                there.reserve_exact(self.reads[*read].range.as_ref().map_or(0, |_| (range.end - range.start) as usize));
            }
            there.extend_from_slice(&piece[part]);
            let is_complete = range.end <= end;
            if is_complete {
                take(*read, std::mem::take(there).into());
            }
            !is_complete
        });
    }

    /// The object has no more bytes, so what is there of the other reads is all of them.
    fn end(&mut self, mut take: impl FnMut(usize, Bytes)) {
        self.open.drain(..).for_each(|(read, there)| take(read, there.into()));
    }
}

/// What `work` gives, or `None` once `ended` is over. `ended` is asked first every time, and after it `work` does
/// nothing more: when a store ends, a request that waited for a slot gets the slot of one that ended before it, and
/// from there it would open a connection only to close it.
async fn unless<T>(ended: impl Future<Output = ()>, work: impl Future<Output = T>) -> Option<T> {
    let (mut ended, mut work) = (pin!(ended), pin!(work));
    poll_fn(|context| match ended.as_mut().poll(context) {
        Poll::Ready(()) => Poll::Ready(None),
        Poll::Pending => work.as_mut().poll(context).map(Some),
    })
    .await
}

/// A request of [`Store::start`] that has not ended: its callback, and its place in the count of its store.
struct Open<F> {
    remote: Arc<Remote>,
    done: Option<F>,
}

impl<F: FnMut(Result<(usize, Loaded)>) + Send> Open<F> {
    fn new(remote: Arc<Remote>, done: F) -> Self {
        *lock(&remote.open) += 1;
        Open { remote, done: Some(done) }
    }

    /// Reads and answers read by read, until the store is closed.
    async fn read(mut self, reads: Vec<ReadRange>, versions: Vec<Option<Arc<str>>>) {
        let remote = self.remote.clone();
        // Made before the look at `is_closed`, so that a store that is closed between the two is not missed.
        let closed = pin!(remote.closed.notified());
        if remote.is_closed.load(SeqCst) {
            return;
        }
        let Some(done) = &mut self.done else { return };
        let reading = remote.read(&reads, &versions, |read, loaded| done(Ok((read, loaded))));
        if let Some(Err(error)) = unless(closed, reading).await {
            done(Err(error));
        }
    }
}

impl<F> Drop for Open<F> {
    fn drop(&mut self) {
        // Before the count, so that a store that has waited for the count finds no callback left.
        drop(self.done.take());
        let mut open = lock(&self.remote.open);
        *open -= 1;
        if *open == 0 {
            self.remote.none_open.notify_all();
        }
    }
}

impl Store {
    /// A store that keeps at most `requests` requests open and records nothing.
    pub fn new(requests: usize) -> Store {
        Store::with_recorder(requests, None)
    }

    /// One that records what it does.
    pub fn with_recorder(requests: usize, recorder: Option<Arc<StoreRecorder>>) -> Store {
        Store::with_waits(requests, PATIENCE, FIRST_WAIT, recorder)
    }

    fn with_waits(
        requests: usize,
        patience: Duration,
        first_wait: Duration,
        recorder: Option<Arc<StoreRecorder>>,
    ) -> Store {
        if let Some(recorder) = &recorder {
            recorder.capacity.set(requests.max(1) as u64);
        }
        let remote = Remote {
            slots: Semaphore::new(requests.max(1)),
            shared: OnceLock::new(),
            servers: Mutex::default(),
            buckets: Mutex::default(),
            patience,
            first_wait,
            is_stopped: AtomicBool::new(false),
            stop: Notify::new(),
            is_closed: AtomicBool::new(false),
            closed: Notify::new(),
            open: Mutex::new(0),
            none_open: Condvar::new(),
            recorder,
        };
        Store { remote: Arc::new(remote) }
    }

    /// Whether an address names a local file.
    pub fn is_local(object: &str) -> bool {
        !object.contains("://") || object.starts_with("file://")
    }

    /// Reads ranges of local files on this thread.
    pub fn read_local(&self, reads: &[ReadRange]) -> Result<Vec<Bytes>> {
        let mut open: Option<(&str, File)> = None;
        let mut answers = Vec::with_capacity(reads.len());
        for read in reads {
            let path = read.object.strip_prefix("file://").unwrap_or(&read.object);
            let failed = |e: std::io::Error| Error::io(format!("{path}: {e}"));
            if open.as_ref().is_none_or(|(name, _)| *name != path) {
                match File::open(path) {
                    Ok(file) => open = Some((path, file)),
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound && read.range.is_none() => {
                        answers.push(Bytes::new());
                        continue;
                    }
                    Err(e) => return Err(failed(e)),
                }
            }
            let Some((_, file)) = &open else { unreachable!() };
            let size = file.metadata().map_err(failed)?.len();
            let range = read.range.clone().map_or(0..size, |range| range.start.min(size)..range.end.min(size));
            let mut bytes = vec![0; (range.end - range.start) as usize];
            file.read_exact_at(&mut bytes, range.start).map_err(failed)?;
            answers.push(Bytes::from(bytes));
        }
        if let Some(recorder) = &self.remote.recorder {
            recorder.bytes_read.add(answers.iter().map(|bytes| bytes.len() as u64).sum());
        }
        Ok(answers)
    }

    /// What this store records in.
    pub fn recorder(&self) -> Option<&Arc<StoreRecorder>> {
        self.remote.recorder.as_ref()
    }

    /// Starts to read ranges of remote objects and returns at once. `versions` has for each read the version that its
    /// object must have, or `None` for any; the reads of one object expect the same. `done` gets the number of each read
    /// and its bytes when the last of them has arrived, in any order; or an error, and then nothing more. It is called on
    /// an io thread and must not wait there. It is dropped, whatever it has got, if the store is closed first.
    pub fn start(
        &self,
        reads: Vec<ReadRange>,
        versions: Vec<Option<Arc<str>>>,
        done: impl FnMut(Result<(usize, Loaded)>) + Send + 'static,
    ) -> Result<()> {
        let io = self.remote.shared()?.io()?;
        io.spawn(Open::new(self.remote.clone(), done).read(reads, versions));
        Ok(())
    }

    /// Makes every read and every listing of remote objects end with [`Error::cancelled`] at once: those that are under
    /// way and all that come later.
    pub fn stop(&self) {
        self.remote.is_stopped.store(true, SeqCst);
        self.remote.stop.notify_waiters();
    }

    /// Ends every request that is still open, without a call of its `done`, and waits until each has dropped it.
    /// Nothing can be read afterwards.
    pub fn close(&self) {
        self.remote.is_closed.store(true, SeqCst);
        self.remote.closed.notify_waiters();
        // An io thread would wait for itself.
        if Handle::try_current().is_ok() {
            return;
        }
        // Each open request ends at its next step on an io thread and drops its callback there. A lookup or a
        // connection that it began may go on: they belong to the process and hold nothing of the run.
        let open = lock(&self.remote.open);
        drop(self.remote.none_open.wait_timeout_while(open, CLOSING, |open| *open > 0));
    }

    /// The objects under an address, sorted by name; the object itself if the address is one. Waits for the answer.
    pub fn list(&self, address: &str) -> Result<Vec<Listed>> {
        if is_s3(address) {
            return self.remote.to_wait()?.io()?.block_on(self.remote.list(address));
        }
        if !Store::is_local(address) {
            let message = format!("{address}: only local directories and s3:// addresses can be listed");
            return Err(Error::unsupported(message));
        }
        let path = Path::new(address.strip_prefix("file://").unwrap_or(address));
        let failed = |e: std::io::Error| Error::io(format!("{}: {e}", path.display()));
        let about = path.metadata().map_err(failed)?;
        let file = |path: &Path, size| Listed { name: path.display().to_string(), size, version: None };
        if !about.is_dir() {
            return Ok(vec![file(path, about.len())]);
        }
        let mut found = vec![];
        for entry in path.read_dir().map_err(failed)? {
            let entry = entry.map_err(failed)?.path();
            // Not the entry's own metadata: that of a link is not that of the file.
            let about = entry.metadata().map_err(failed)?;
            if about.is_file() {
                found.push(file(&entry, about.len()));
            }
        }
        found.sort();
        Ok(found)
    }

    /// The names, not the paths, of the folders directly under a local directory, sorted.
    pub fn folders(&self, address: &str) -> Result<Vec<String>> {
        if !Store::is_local(address) {
            return Err(Error::unsupported(format!("{address}: only local directories can be listed")));
        }
        let path = Path::new(address.strip_prefix("file://").unwrap_or(address));
        let failed = |e: std::io::Error| Error::io(format!("{}: {e}", path.display()));
        let mut found = vec![];
        for entry in path.read_dir().map_err(failed)? {
            let entry = entry.map_err(failed)?;
            // Follows links, as `list` does.
            if entry.path().is_dir() {
                found.push(entry.file_name().to_string_lossy().into_owned());
            }
        }
        found.sort();
        Ok(found)
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        self.close();
    }
}

/// The version that an `ETag` names. A listing and a read put it in quotes, and not every store does so in both.
fn version(tag: Option<&str>) -> Option<Arc<str>> {
    tag.map(|tag| tag.trim_matches('"').into())
}

impl Remote {
    /// What the process keeps for its stores.
    fn shared(&self) -> Result<&Arc<Shared>> {
        if self.shared.get().is_none() {
            // A second caller may have been faster. It has set the same one.
            let _ = self.shared.set(Shared::of_process()?);
        }
        self.shared.get().ok_or_else(|| Error::internal("no io threads"))
    }

    /// [`Remote::shared`] for a call that waits on this thread for its answer, which a thread of a tokio runtime
    /// must not do.
    fn to_wait(&self) -> Result<&Arc<Shared>> {
        match Handle::try_current() {
            Ok(_) => Err(Error::internal("a store was read on a thread of a tokio runtime")),
            Err(_) => self.shared(),
        }
    }

    /// The client of the server or the bucket that `object` lies on, and the object's name there.
    fn client(&self, object: &str) -> Result<(Arc<dyn ObjectStore>, Key)> {
        let (scheme, rest) = object.split_once("://").unwrap_or(("", object));
        if scheme == "s3" {
            let (bucket, key) = in_bucket(object)?;
            let client: Arc<dyn ObjectStore> = self.bucket(bucket)?;
            return Ok((client, key));
        }
        if !matches!(scheme, "http" | "https") {
            return Err(Error::unsupported(format!("{object}: only http, https, s3 and local files can be read")));
        }
        // It would become a part of the name, and a chunk of that name is absent, which reads as cells without data.
        if rest.contains(['?', '#']) {
            return Err(Error::unsupported(format!("{object}: an address with a query, such as a signed one")));
        }
        let (host, name) = rest.split_once('/').unwrap_or((rest, ""));
        let server = format!("{scheme}://{host}");
        let key = Key::from_url_path(name).map_err(|e| Error::invalid(format!("{object}: {e}")))?;
        let mut servers = lock(&self.servers);
        if let Some(client) = servers.get(&server) {
            return Ok((client.clone(), key));
        }
        let client = self.shared()?.server(&server)?;
        servers.insert(server, client.clone());
        Ok((client, key))
    }

    /// The client of a bucket: the one that the process keeps for the `AWS_` variables as they are when this store
    /// first names the bucket.
    fn bucket(&self, name: &str) -> Result<Arc<AmazonS3>> {
        let mut buckets = lock(&self.buckets);
        if let Some(client) = buckets.get(name) {
            return Ok(client.clone());
        }
        let client = self.shared()?.bucket(name)?;
        buckets.insert(name.into(), client.clone());
        Ok(client)
    }

    /// The objects directly under an `s3://` address, or the one object that it names.
    async fn list(&self, address: &str) -> Result<Vec<Listed>> {
        // As in `read`.
        let stop = pin!(self.stop.notified());
        if self.is_stopped.load(SeqCst) {
            return Err(Error::cancelled("stopped"));
        }
        unless(stop, self.listed(address)).await.unwrap_or_else(|| Err(Error::cancelled("stopped")))
    }

    async fn listed(&self, address: &str) -> Result<Vec<Listed>> {
        let (bucket, key) = in_bucket(address)?;
        let client = self.bucket(bucket)?;
        // Without the delimiter at its end, `data` would also find the objects of `database`.
        let prefix = (!key.as_ref().is_empty()).then(|| format!("{key}/"));
        let (mut found, mut has_folders, mut token) = (vec![], false, None);
        loop {
            // A page is one request, so each has its own attempts and its own patience.
            let page = || {
                let delimiter = Some("/".into());
                let options = PaginatedListOptions { delimiter, page_token: token.clone(), ..Default::default() };
                self.page(&client, prefix.as_deref(), options)
            };
            let PaginatedListResult { result, page_token } = self.answered(address, page).await?;
            has_folders |= !result.common_prefixes.is_empty();
            // A store may hold an empty object under the name of the folder itself.
            let objects = result.objects.into_iter().filter(|object| object.location != key);
            found.extend(objects.map(|object| Listed {
                name: format!("s3://{bucket}/{}", object.location),
                size: object.size,
                version: version(object.e_tag.as_deref()),
            }));
            token = page_token;
            if token.is_none() {
                break;
            }
        }
        if found.is_empty() && !has_folders && prefix.is_some() {
            match self.answered(address, || self.about(&*client, &key)).await? {
                // Under the name it was asked for, by which the caller knows that it is one object.
                Some((size, version)) => found.push(Listed { name: address.to_string(), size, version }),
                None => return Err(Error::io(format!("{address}: no object and no folder has this name"))),
            }
        }
        found.sort();
        Ok(found)
    }

    /// The failure of a step that brought nothing for `patience`. A request to a bucket that has no credentials yet
    /// asks for them first, and that has no limit of its own.
    fn stalled(&self, of_bucket: bool) -> Failure {
        let from = if of_bucket { ", from the bucket or from where its credentials come from" } else { "" };
        Failure::passing(format!("no answer for {:?}{from}", self.patience))
    }

    async fn page(
        &self,
        client: &AmazonS3,
        prefix: Option<&str>,
        options: PaginatedListOptions,
    ) -> std::result::Result<PaginatedListResult, Failure> {
        let stalled = |_| self.stalled(true);
        let answer = timeout(self.patience, client.list_paginated(prefix, options)).await.map_err(stalled)?;
        answer.map_err(|error| Failure::of(&error, true))
    }

    /// The size and the version of an object of a bucket, or `None` if there is none of this name.
    async fn about(
        &self,
        client: &dyn ObjectStore,
        key: &Key,
    ) -> std::result::Result<Option<(u64, Option<Arc<str>>)>, Failure> {
        let stalled = |_| self.stalled(true);
        let options = GetOptions { head: true, ..GetOptions::default() };
        match timeout(self.patience, client.get_opts(key, options)).await.map_err(stalled)? {
            Ok(answer) => Ok(Some((answer.meta.size, version(answer.meta.e_tag.as_deref())))),
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(error) => Err(Failure::of(&error, true)),
        }
    }

    /// Reads all ranges at the same time, and calls `take` with the place and the bytes of each as soon as it is there.
    /// `versions` as in [`Store::start`].
    async fn read(
        &self,
        reads: &[ReadRange],
        versions: &[Option<Arc<str>>],
        take: impl FnMut(usize, Loaded) + Send,
    ) -> Result<()> {
        // Made before the look at `is_stopped`, so that a stop between the two is not missed.
        let stop = pin!(self.stop.notified());
        if self.is_stopped.load(SeqCst) {
            return Err(Error::cancelled("stopped"));
        }
        // The requests are steps of one task, so none ever waits for this lock.
        let take = Mutex::new(take);
        for (read, _) in reads.iter().enumerate().filter(|(_, read)| is_empty(read)) {
            (*lock(&take))(read, Loaded { bytes: Bytes::new(), version: versions[read].clone() });
        }
        let requests = join(reads);
        let answers = requests.iter().map(|request| self.request(request, reads, &versions[request.answers[0]], &take));
        let answers = try_join_all(answers);
        unless(stop, answers).await.unwrap_or_else(|| Err(Error::cancelled("stopped"))).map(drop)
    }

    /// Sends a request until all of it has arrived. `expected` is the version that its object must have, if any.
    async fn request(
        &self,
        request: &Joined,
        reads: &[ReadRange],
        expected: &Option<Arc<str>>,
        take: &Mutex<impl FnMut(usize, Loaded) + Send>,
    ) -> Result<()> {
        let (client, key) = self.client(&request.object)?;
        let hides = is_s3(&request.object);
        let mut attempts = self.attempts(&request.object).await?;
        let mut arriving = Arriving::new(request, reads);
        let mut version = expected.clone();
        loop {
            let range = request.range.as_ref().map(|range| arriving.at..range.end);
            if range.is_none() {
                (arriving, version) = (Arriving::new(request, reads), expected.clone());
            }
            let attempt = self.attempt(&*client, &key, range, hides, &mut version, |piece, version| {
                let mut take = lock(take);
                let take = |read, bytes| (*take)(read, Loaded { bytes, version: version.clone() });
                match piece {
                    Some(piece) => arriving.add(piece, take),
                    None => arriving.end(take),
                }
            });
            let Err(failure) = self.sent(attempt).await else { return Ok(()) };
            // The connection may fail after the last byte.
            if request.range.is_some() && arriving.open.is_empty() {
                return Ok(());
            }
            attempts.again(failure).await?;
        }
    }

    /// Sends a request for `object` until it is answered. `send` is one attempt.
    async fn answered<T, A>(&self, object: &str, send: impl Fn() -> A) -> Result<T>
    where
        A: Future<Output = std::result::Result<T, Failure>>,
    {
        let mut attempts = self.attempts(object).await?;
        loop {
            match self.sent(send()).await {
                Ok(found) => return Ok(found),
                Err(failure) => attempts.again(failure).await?,
            }
        }
    }

    /// Waits for a slot, which a request keeps through all its attempts.
    async fn attempts<'a>(&'a self, object: &'a str) -> Result<Attempts<'a>> {
        let slot = self.slots.acquire().await.map_err(|_| Error::internal("the store is closed"))?;
        Ok(Attempts { remote: self, object, made: 0, wait: self.first_wait, _slot: slot })
    }

    /// Makes one attempt and records it.
    async fn sent<T>(
        &self,
        attempt: impl Future<Output = std::result::Result<T, Failure>>,
    ) -> std::result::Result<T, Failure> {
        let sent = self.recorder.as_deref().map(Sent::new);
        let answer = ASKING.scope(self.recorder.clone(), attempt).await;
        if let Some(sent) = sent {
            sent.ended(answer.is_ok());
        }
        answer
    }

    /// Calls `take` with every piece of the answer in turn, and with `None` when it is complete, each time with the
    /// version of the object.
    ///
    /// `version` is the one that was expected or that the attempt before has met, and becomes that of this answer. An
    /// answer with another is refused: its bytes and those that are there would be of two objects.
    async fn attempt(
        &self,
        client: &dyn ObjectStore,
        key: &Key,
        range: Option<Range<u64>>,
        hides: bool,
        version: &mut Option<Arc<str>>,
        mut take: impl FnMut(Option<&Bytes>, &Option<Arc<str>>),
    ) -> std::result::Result<(), Failure> {
        let stalled = |_| self.stalled(hides);
        let whole = range.is_none();
        let options = GetOptions { range: range.map(GetRange::Bounded), ..GetOptions::default() };
        let answer = match timeout(self.patience, client.get_opts(key, options)).await.map_err(stalled)? {
            Ok(answer) => Some(answer),
            Err(object_store::Error::NotFound { .. }) if whole => None,
            // The range begins at the end of the object or beyond it.
            Err(error) if status(&error) == Some(416) => None,
            Err(error) => return Err(Failure::of(&error, hides)),
        };
        if let Some(answer) = answer {
            let found = crate::version(answer.meta.e_tag.as_deref());
            if version.is_some() && found.is_some() && *version != found {
                let message = "the object was replaced while it was read".to_string();
                return Err(Failure { message, can_pass: false });
            }
            if found.is_some() {
                *version = found;
            }
            let size = answer.range.end - answer.range.start;
            let mut pieces = answer.into_stream();
            let mut came = 0;
            while let Some(piece) = timeout(self.patience, pieces.next()).await.map_err(stalled)? {
                let piece = piece.map_err(|error| Failure::of(&error, hides))?;
                came += piece.len() as u64;
                if let Some(recorder) = &self.recorder {
                    recorder.bytes_read.add(piece.len() as u64);
                }
                take(Some(&piece), version);
            }
            if came != size {
                return Err(Failure::passing(format!("the answer has {came} bytes in place of {size}")));
            }
        }
        take(None, version);
        Ok(())
    }
}

/// The attempts of one request. It keeps its slot while it waits between two, so that a server in trouble does not get
/// more requests than before.
struct Attempts<'a> {
    remote: &'a Remote,
    object: &'a str,
    /// Those that have failed.
    made: u32,
    wait: Duration,
    _slot: SemaphorePermit<'a>,
}

impl Attempts<'_> {
    /// Waits before the next attempt. The error is that of `failure` if there is to be none.
    async fn again(&mut self, failure: Failure) -> Result<()> {
        let object = self.object;
        self.made += 1;
        if !failure.can_pass {
            return Err(Error::io(format!("{object}: {}", failure.message)));
        }
        if self.made == ATTEMPTS {
            return Err(Error::io(format!("{object}: {} ({ATTEMPTS} attempts)", failure.message)));
        }
        // Between half of the wait and all of it, so that requests that failed together do not come back together.
        // Every `RandomState` has other keys.
        let random = RandomState::new().hash_one(self.made) as u32 as f64 / u32::MAX as f64;
        sleep(self.wait.mul_f64(0.5 + random / 2.)).await;
        self.wait *= 2;
        if let Some(recorder) = &self.remote.recorder {
            recorder.repeated.add(1);
            recorder.event(Tier::CountersPlusEvents, "request.repeated", || {
                vec![
                    ("object", object.into()),
                    ("attempt", (self.made as u64 + 1).into()),
                    ("reason", failure.message.into()),
                ]
            });
        }
        Ok(())
    }
}

/// A request that is under way. Also one that is given up in the middle, because the run ends, is no longer in flight.
struct Sent<'a>(&'a StoreRecorder, Instant);

impl<'a> Sent<'a> {
    fn new(recorder: &'a StoreRecorder) -> Self {
        recorder.requests.add(1);
        recorder.in_flight.add(1);
        Sent(recorder, Instant::now())
    }

    fn ended(self, is_answered: bool) {
        self.0.request_micros.observe(self.1.elapsed().as_micros() as u64);
        if !is_answered {
            self.0.failed.add(1);
        }
    }
}

impl Drop for Sent<'_> {
    fn drop(&mut self) {
        self.0.in_flight.sub(1);
    }
}

/// Why an attempt failed.
struct Failure {
    message: String,
    /// Whether the same request can succeed later.
    can_pass: bool,
}

impl Failure {
    fn passing(message: String) -> Failure {
        Failure { message, can_pass: true }
    }

    /// `hides` is for an answer whose body must not be repeated, as that of a bucket.
    fn of(error: &object_store::Error, hides: bool) -> Failure {
        let can_pass = match status(error) {
            // 501: the server does not know the request.
            Some(status) => matches!(status, 408 | 429 | 500 | 502..=599),
            // Without a status, no complete answer came. The other kinds say that the request cannot be sent at all.
            None => cause::<HttpError>(error).is_some_and(|error| error.kind() != HttpErrorKind::InvalidRequest),
        };
        let refused = cause::<RetryError>(error).and_then(|refused| Some((refused.status()?, refused.body())));
        let message = match refused {
            Some((status, body)) if hides => said(&status.to_string(), body.unwrap_or("")),
            _ => error.to_string(),
        };
        Failure { message, can_pass }
    }
}

/// What a bucket answered, without the body: the status and, if the body is the XML of an S3 error, its code and its
/// message.
fn said(status: &str, body: &str) -> String {
    let part = |name: &str| {
        let after = body.split_once(&format!("<{name}>"))?.1;
        Some(after.split_once(&format!("</{name}>"))?.0)
    };
    match (part("Code"), part("Message")) {
        (Some(code), Some(message)) => format!("{status} ({code}: {message})"),
        (Some(code), None) => format!("{status} ({code})"),
        _ => status.to_string(),
    }
}

fn is_s3(object: &str) -> bool {
    object.starts_with("s3://")
}

/// The bucket of an `s3://` address and the name in it, which is empty for the bucket itself.
fn in_bucket(address: &str) -> Result<(&str, Key)> {
    let rest = address.strip_prefix("s3://").unwrap_or(address);
    let (bucket, name) = rest.split_once('/').unwrap_or((rest, ""));
    if bucket.is_empty() {
        return Err(Error::invalid(format!("{address}: an s3 address is s3://bucket/name")));
    }
    // As it is, and not as a URL: a name in a bucket may hold `%`, `?` and `#`.
    let key = Key::parse(name).map_err(|e| Error::invalid(format!("{address}: {e}")))?;
    Ok((bucket, key))
}

/// How every client is made. What `ClientOptions` cannot set stays as `reqwest` has it, and is to be read again when
/// `reqwest` is upgraded: keepalive after 15 seconds without traffic, 30 seconds for the server to acknowledge what
/// was sent, at most 10 redirects, and the proxies that `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY` and `NO_PROXY` name.
fn options(names: &Names) -> ClientOptions {
    ClientOptions::new()
        .with_allow_http(true)
        // Of a request as a whole: `Remote::attempt` limits each of its steps, and a large answer may take long.
        .with_timeout_disabled()
        .with_connect_timeout(CONNECT)
        // One connection for each open request: `DESIGN.md`, "Reading from a distant store".
        .with_http1_only()
        .with_pool_idle_timeout(IDLE)
        .with_dns_resolver(Arc::new(names.clone()))
}

/// [`Attempts`] sends a request again, so the client does not.
fn once() -> RetryConfig {
    RetryConfig { max_retries: 0, ..RetryConfig::default() }
}

/// The HTTP status that a request failed with, if there was an answer.
fn status(error: &object_store::Error) -> Option<u16> {
    cause::<RetryError>(error)?.status().map(|status| status.as_u16())
}

/// The first error of this type among the causes of `error`.
fn cause<T: std::error::Error + 'static>(error: &object_store::Error) -> Option<&T> {
    let mut at: &(dyn std::error::Error + 'static) = error;
    loop {
        match at.downcast_ref() {
            Some(found) => return Some(found),
            None => at = at.source()?,
        }
    }
}

/// How many requests these reads become when they are read together, as those of a split are: 0 for local files.
pub fn requests(reads: &[ReadRange]) -> usize {
    join(reads).iter().filter(|request| !Store::is_local(&request.object)).count()
}

/// Whether a read needs no request, because its range has no bytes.
fn is_empty(read: &ReadRange) -> bool {
    read.range.as_ref().is_some_and(|range| range.is_empty())
}

/// Reads of one object that touch or nearly touch, as one request each.
fn join(reads: &[ReadRange]) -> Vec<Joined> {
    let mut order: Vec<usize> = (0..reads.len()).filter(|&at| !is_empty(&reads[at])).collect();
    order.sort_by_key(|&at| (&reads[at].object, reads[at].range.as_ref().map(|r| r.start)));
    let mut requests: Vec<Joined> = vec![];
    for at in order {
        let read = &reads[at];
        if let (Some(last), Some(range)) = (requests.last_mut(), &read.range)
            && last.object == read.object
            && let Some(all) = &mut last.range
            && range.start <= all.end + JOIN_GAP
        {
            all.end = all.end.max(range.end);
            last.answers.push(at);
        } else {
            requests.push(Joined { object: read.object.clone(), range: read.range.clone(), answers: vec![at] });
        }
    }
    requests
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Write};
    use std::net::{Ipv4Addr, Ipv6Addr, TcpListener, TcpStream};
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use nautilus_core::telemetry::{EventLog, Value};

    use super::*;

    impl Store {
        /// Reads local or remote ranges and waits for them.
        fn read(&self, reads: &[ReadRange]) -> Result<Vec<Bytes>> {
            if reads.iter().all(|read| Store::is_local(&read.object)) {
                return self.read_local(reads);
            }
            Ok(self.load(reads, &vec![None; reads.len()])?.into_iter().map(|loaded| loaded.bytes).collect())
        }

        fn load(&self, reads: &[ReadRange], versions: &[Option<Arc<str>>]) -> Result<Vec<Loaded>> {
            let mut found = vec![Loaded { bytes: Bytes::new(), version: None }; reads.len()];
            let read = self.remote.read(reads, versions, |read, loaded| found[read] = loaded);
            self.remote.to_wait()?.io()?.block_on(read)?;
            Ok(found)
        }
    }

    #[test]
    fn neighbours_become_one_request() {
        let (a, b): (Arc<str>, Arc<str>) = ("http://h/a".into(), "http://h/b".into());
        let part = |object: &Arc<str>, range| ReadRange::part(object.clone(), range);
        let reads = [part(&a, 108..200), part(&b, 0..50), part(&a, 0..100), part(&a, 1_000_000..1_000_010)];
        let requests = join(&reads);
        assert_eq!(
            requests.iter().map(|r| r.range.clone().unwrap()).collect::<Vec<_>>(),
            [0..200, 1_000_000..1_000_010, 0..50]
        );
        assert_eq!(requests[0].answers, [2, 0]);
    }

    #[test]
    fn an_absent_object_is_empty_only_if_it_was_asked_for_as_a_whole() {
        let store = Store::new(1);
        let object: Arc<str> = "/no/such/file".into();
        let whole = ReadRange { object: object.clone(), range: None, size: 10 };
        assert!(store.read(&[whole]).unwrap()[0].is_empty());
        assert!(store.read(&[ReadRange::part(object, 0..10)]).is_err());
    }

    #[test]
    fn a_range_beyond_the_end_gives_the_bytes_there_are() {
        let store = Store::new(1);
        let object: Arc<str> = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml").into();
        let all = std::fs::read(&*object).unwrap();
        let part = |range| ReadRange::part(object.clone(), range);
        let found = store.read(&[part(0..1 << 20), part(5..9), part(1 << 20..1 << 21)]).unwrap();
        assert_eq!((&found[0][..], &found[1][..], &found[2][..]), (&all[..], &all[5..9], &[][..]));
    }

    /// Serves a body of 100,000 bytes on 127.0.0.1. `fault` says what is wrong with the answer to the request of this
    /// number, counted from 0.
    struct Server {
        address: String,
        requests: Arc<AtomicU64>,
        /// How many connections it has accepted.
        connections: Arc<AtomicU64>,
    }

    #[derive(Clone, Copy, PartialEq)]
    enum Fault {
        None,
        /// This status in place of the bytes.
        Status(u16),
        /// Closes the connection in the middle of the body.
        Cut,
        /// Sends the head of the answer and half of the body, and then nothing.
        Stall,
        /// Accepts the request and never answers.
        Silence,
        /// Answers with the ETag of another object. All other answers have the same one.
        Replaced,
    }

    fn body() -> Vec<u8> {
        (0..100_000u32).map(|at| (at * 7 % 251) as u8).collect()
    }

    impl Server {
        fn start(fault: impl Fn(u64) -> Fault + Send + Sync + 'static) -> Server {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let address = format!("http://{}/data/x.bin", listener.local_addr().unwrap());
            let (requests, fault) = (Arc::new(AtomicU64::new(0)), Arc::new(fault));
            let connections = Arc::new(AtomicU64::new(0));
            let (counted, accepted) = (requests.clone(), connections.clone());
            std::thread::spawn(move || {
                for connection in listener.incoming() {
                    accepted.fetch_add(1, Relaxed);
                    let (counted, fault) = (counted.clone(), fault.clone());
                    std::thread::spawn(move || serve(connection.unwrap(), &counted, &*fault));
                }
            });
            Server { address, requests, connections }
        }

        /// The address of the body under a name in place of 127.0.0.1, for a store whose [`Names`] know that name.
        fn named(&self, host: &str) -> Arc<str> {
            self.address.replace("127.0.0.1", host).into()
        }

        fn part(&self, range: Range<u64>) -> ReadRange {
            ReadRange::part((*self.address).into(), range)
        }
    }

    fn serve(connection: TcpStream, requests: &AtomicU64, fault: &dyn Fn(u64) -> Fault) {
        let mut lines = BufReader::new(connection.try_clone().unwrap()).lines();
        let mut connection = connection;
        let all = body();
        loop {
            let head: Vec<String> =
                lines.by_ref().map_while(|line| line.ok()).take_while(|line| !line.is_empty()).collect();
            if head.is_empty() {
                return;
            }
            let range =
                head.iter().find_map(|line| line.to_lowercase().strip_prefix("range: bytes=").map(String::from));
            let (status, range) = match range {
                Some(range) => {
                    let (from, to) = range.split_once('-').unwrap();
                    (206, from.parse().unwrap()..all.len().min(to.parse::<usize>().unwrap() + 1))
                }
                None => (200, 0..all.len()),
            };
            let fault = fault(requests.fetch_add(1, Relaxed));
            let refused = match fault {
                Fault::Status(status) => Some(status),
                _ => (range.start >= all.len()).then_some(416),
            };
            if let Some(status) = refused {
                write!(connection, "HTTP/1.1 {status} No\r\nContent-Length: 0\r\n\r\n").unwrap();
                continue;
            }
            let wait = || std::thread::sleep(Duration::from_secs(60));
            if fault == Fault::Silence {
                wait();
            }
            let place = format!("Content-Range: bytes {}-{}/{}\r\n", range.start, range.end - 1, all.len());
            let version = if fault == Fault::Replaced { "new" } else { "old" };
            let head = format!("Content-Length: {}\r\nETag: \"{version}\"\r\n{place}", range.len());
            write!(connection, "HTTP/1.1 {status} OK\r\n{head}\r\n").unwrap();
            let sent = if matches!(fault, Fault::Cut | Fault::Stall) { range.len() / 2 } else { range.len() };
            let _ = connection.write_all(&all[range][..sent]);
            match fault {
                Fault::Cut => return,
                Fault::Stall => wait(),
                _ => {}
            }
        }
    }

    const SHORT: Duration = Duration::from_millis(200);

    #[test]
    fn a_failure_that_can_pass_is_repaired_by_another_attempt() {
        let faults = [Fault::Status(503), Fault::Status(429), Fault::Cut, Fault::Stall, Fault::Silence];
        for (number, fault) in faults.into_iter().enumerate() {
            // The first two attempts fail, and the reads after them do not.
            let server = Server::start(move |request| if request < 2 { fault } else { Fault::None });
            let log = Arc::new(EventLog::new(Tier::CountersPlusEvents, 10));
            let recorder = Arc::new(StoreRecorder::new(log.clone()));
            let store = Store::with_waits(4, SHORT, FIRST_WAIT, Some(recorder.clone()));
            let reads = [server.part(0..50_000), server.part(50_010..100_000)];
            let found = store.read(&reads).unwrap();
            assert_eq!((&found[0][..], &found[1][..]), (&body()[..50_000], &body()[50_010..]), "fault {number}");
            let StoreRecorder { requests, repeated, failed, bytes_read, .. } = &*recorder;
            let counted = [requests, repeated, failed, bytes_read].map(|counter| counter.value());
            assert_eq!(counted, [3, 2, 2, 100_000], "fault {number}");
            assert_eq!(recorder.request_micros.data().unwrap().count, 3);
            assert_eq!(recorder.in_flight.data().map(|level| (level.last, level.max)), Some((0, 1)));
            let (events, _) = log.events();
            assert_eq!(events.len(), 2);
            assert_eq!((events[1].name, &events[1].fields[1].1), ("request.repeated", &Value::Number(3)));
            // An object read as a whole takes the same way.
            let whole = ReadRange { object: (*server.address).into(), range: None, size: 100_000 };
            assert_eq!(store.read(&[whole]).unwrap()[0], body());
        }
    }

    #[test]
    fn a_read_is_there_before_the_rest_of_its_request() {
        // The answer stops in the middle. The first attempt after that brings the rest.
        let server = Server::start(|request| if request == 0 { Fault::Stall } else { Fault::None });
        let store = Store::with_waits(1, Duration::from_secs(1), FIRST_WAIT, None);
        // The third has no bytes, and the last ends beyond the object.
        let ranges = [60_000..100_000, 0..40_000, 5..5, 40_000..60_000, 100_000..200_000];
        let reads = ranges.clone().map(|range| server.part(range)).to_vec();
        let (send, arrived) = std::sync::mpsc::channel();
        let start = Instant::now();
        let done = move |read: Result<(usize, Loaded)>| send.send((read.unwrap(), start.elapsed())).unwrap();
        store.start(reads, vec![None; 5], done).unwrap();
        let found: Vec<_> = arrived.iter().collect();
        assert_eq!(found.iter().map(|((read, _), _)| *read).collect::<Vec<_>>(), [2, 1, 3, 0, 4]);
        assert!(found[1].1 < Duration::from_millis(900) && found[2].1 >= Duration::from_secs(1), "{found:?}");
        for ((read, loaded), _) in &found {
            let range = ranges[*read].clone();
            assert_eq!(loaded.bytes[..], body()[range.start as usize..range.end.min(100_000) as usize]);
        }
        assert_eq!(server.requests.load(Relaxed), 2);
    }

    #[test]
    fn two_versions_of_an_object_are_never_joined() {
        let server = Server::start(|request| if request == 0 { Fault::Cut } else { Fault::Replaced });
        let store = Store::with_waits(1, SHORT, FIRST_WAIT, None);
        let error = store.read(&[server.part(0..100_000)]).unwrap_err();
        assert!(error.message.ends_with("the object was replaced while it was read"), "{error}");
        // One that is read as a whole begins again, so all of it is of the new version.
        let server = Server::start(|request| if request == 0 { Fault::Cut } else { Fault::Replaced });
        let whole = ReadRange { object: (*server.address).into(), range: None, size: 100_000 };
        assert_eq!(store.read(&[whole]).unwrap()[0], body());
    }

    #[test]
    fn a_read_says_its_version_and_refuses_another() {
        let server = Server::start(|request| if request == 0 { Fault::None } else { Fault::Replaced });
        let store = Store::new(1);
        let reads = [server.part(0..10)];
        let first = store.load(&reads, &[None]).unwrap().remove(0);
        assert_eq!(first.version.as_deref(), Some("old"));
        let error = store.load(&reads, &[first.version]).unwrap_err();
        assert!(error.message.ends_with("the object was replaced while it was read"), "{error}");
        assert_eq!(store.load(&reads, &[Some("new".into())]).unwrap()[0].bytes, first.bytes);
    }

    #[test]
    fn a_failure_that_cannot_pass_is_an_error_at_once() {
        for status in [400, 401, 403, 404, 501] {
            let server = Server::start(move |_| Fault::Status(status));
            let error = Store::new(1).read(&[server.part(0..10)]).unwrap_err();
            assert_eq!(error.kind, nautilus_core::ErrorKind::Io);
            assert!(error.message.starts_with(&server.address), "{error}");
            assert_eq!(server.requests.load(Relaxed), 1, "{status}");
        }
        let server = Server::start(|_| Fault::Status(404));
        let whole = ReadRange { object: (*server.address).into(), range: None, size: 1 };
        assert!(Store::new(1).read(&[whole]).unwrap()[0].is_empty());
    }

    #[test]
    fn a_failure_that_stays_ends_after_the_last_attempt() {
        let server = Server::start(|_| Fault::Status(503));
        let store = Store::with_waits(1, SHORT, Duration::from_millis(1), None);
        let error = store.read(&[server.part(0..10)]).unwrap_err();
        assert!(error.message.contains("503") && error.message.ends_with("(8 attempts)"), "{error}");
        assert_eq!(server.requests.load(Relaxed), ATTEMPTS as u64);
    }

    #[test]
    fn stop_ends_the_reads_that_wait_and_those_that_come() {
        let server = Server::start(|_| Fault::Silence);
        let store = Store::new(1);
        // The second waits for the slot of the first.
        let reads = [server.part(0..10), server.part(50_000..50_010)];
        std::thread::scope(|threads| {
            let reading = threads.spawn(|| store.read(&reads).unwrap_err());
            while server.requests.load(Relaxed) == 0 {
                std::thread::yield_now();
            }
            let start = std::time::Instant::now();
            store.stop();
            assert_eq!(reading.join().unwrap().kind, nautilus_core::ErrorKind::Cancelled);
            assert!(start.elapsed() < Duration::from_secs(1));
        });
        assert_eq!(store.read(&reads).unwrap_err().kind, nautilus_core::ErrorKind::Cancelled);
        assert_eq!(server.requests.load(Relaxed), 1);
    }

    #[test]
    fn a_range_of_a_remote_object_ends_with_the_object() {
        let server = Server::start(|_| Fault::None);
        let store = Store::new(1);
        let found =
            store.read(&[server.part(99_990..200_000), server.part(300_000..300_010), server.part(5..5)]).unwrap();
        assert_eq!((&found[0][..], found[1].len(), found[2].len()), (&body()[99_990..], 0, 0));
        assert_eq!(server.requests.load(Relaxed), 2);
    }

    #[test]
    fn an_address_that_would_name_another_object_is_refused() {
        let whole = |object: &str| ReadRange { object: object.into(), range: None, size: 1 };
        for address in ["http://127.0.0.1:1/a.tif?key=1", "gs://bucket/a.tif"] {
            let error = Store::new(1).read(&[whole(address)]).unwrap_err();
            assert_eq!(error.kind, nautilus_core::ErrorKind::Unsupported, "{error}");
        }
    }

    #[test]
    fn an_s3_address_is_a_bucket_and_a_name_in_it() {
        let parts = |address| in_bucket(address).map(|(bucket, key)| (bucket, key.to_string()));
        assert_eq!(parts("s3://trips/2024/01.parquet").unwrap(), ("trips", "2024/01.parquet".into()));
        // The name is taken as it is, so one that a listing gave names the same object again.
        assert_eq!(parts("s3://trips/a%20b?c#d").unwrap(), ("trips", "a%20b?c#d".into()));
        for bucket in ["s3://trips", "s3://trips/"] {
            assert_eq!(parts(bucket).unwrap(), ("trips", String::new()));
        }
        for address in ["s3://", "s3:///name", "s3://trips/a//b"] {
            assert_eq!(parts(address).unwrap_err().kind, nautilus_core::ErrorKind::Invalid, "{address}");
        }
    }

    #[test]
    fn only_folders_and_buckets_can_be_listed() {
        let error = Store::new(1).list("http://h/folder").unwrap_err();
        assert_eq!(error.kind, nautilus_core::ErrorKind::Unsupported, "{error}");
        assert_eq!(Store::new(1).list("s3:///name").unwrap_err().kind, nautilus_core::ErrorKind::Invalid);
        // A stopped store does not ask a bucket.
        let store = Store::new(1);
        store.stop();
        assert_eq!(store.list("s3://bucket/folder").unwrap_err().kind, nautilus_core::ErrorKind::Cancelled);
    }

    #[test]
    fn the_answer_of_a_bucket_is_told_without_its_body() {
        let body = "<Error><Code>SignatureDoesNotMatch</Code><Message>Check your key.</Message>\
                    <CanonicalRequest>x-amz-security-token:SECRET</CanonicalRequest></Error>";
        assert_eq!(said("403 Forbidden", body), "403 Forbidden (SignatureDoesNotMatch: Check your key.)");
        assert_eq!(said("403 Forbidden", "<Error><Code>AccessDenied</Code></Error>"), "403 Forbidden (AccessDenied)");
        assert_eq!(said("502 Bad Gateway", "<html>a proxy that repeats SECRET</html>"), "502 Bad Gateway");
        assert_eq!(said("403 Forbidden", ""), "403 Forbidden");
    }

    #[test]
    fn requests_are_counted_as_they_are_joined() {
        let remote = |range| ReadRange::part("http://h/a".into(), range);
        let local = ReadRange::part("/a".into(), 0..10);
        assert_eq!(requests(&[remote(0..10), local, remote(10..20), remote(1 << 20..1 << 21), remote(7..7)]), 2);
    }

    const LOCAL: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);

    /// Names that are asked from `ask`, which gets the number of the lookup, counted from 0, and may take its time.
    fn names(
        again: Duration,
        ask: impl Fn(u64) -> std::io::Result<Vec<IpAddr>> + Send + Sync + 'static,
    ) -> (Names, Arc<AtomicU64>) {
        let asked = Arc::new(AtomicU64::new(0));
        let counted = asked.clone();
        (Names::asking(again, move |_| ask(counted.fetch_add(1, Relaxed))), asked)
    }

    /// Runs what a connection would, on a thread that is no io thread.
    fn wait_for<T>(asking: impl Future<Output = T>) -> T {
        tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap().block_on(asking)
    }

    /// A store that keeps what a process keeps in `shared`, so that a test has names and connections of its own.
    fn store_in(shared: &Arc<Shared>, recorder: Option<Arc<StoreRecorder>>) -> Store {
        let store = Store::with_waits(4, SHORT, FIRST_WAIT, recorder);
        assert!(store.remote.shared.set(shared.clone()).is_ok());
        store
    }

    #[test]
    fn connections_that_open_together_share_one_lookup() {
        let (names, asked) = names(AGAIN, |_| {
            std::thread::sleep(Duration::from_millis(100));
            Ok(vec![LOCAL, IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2))])
        });
        let together = (0..20).map(|_| names.clone().addresses("a.test".into(), None));
        for found in wait_for(futures::future::join_all(together)) {
            let mut found = found.unwrap();
            found.sort();
            assert_eq!(found, [LOCAL, IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2))]);
        }
        // And the connections that come while the answer is kept.
        assert_eq!(wait_for(names.clone().addresses("a.test".into(), None)).unwrap().len(), 2);
        assert_eq!(asked.load(Relaxed), 1);
        // Another name is another lookup.
        wait_for(names.clone().addresses("b.test".into(), None)).unwrap();
        assert_eq!(asked.load(Relaxed), 2);
    }

    #[test]
    fn a_lookup_without_an_answer_gets_a_second_one() {
        let (names, asked) = names(Duration::from_millis(50), |number| {
            // The first is the one that lost a packet.
            std::thread::sleep(Duration::from_secs(if number == 0 { 3 } else { 0 }));
            Ok(vec![LOCAL])
        });
        let start = Instant::now();
        assert_eq!(wait_for(names.clone().addresses("a.test".into(), None)).unwrap(), [LOCAL]);
        assert!(start.elapsed() < Duration::from_secs(2), "{:?}", start.elapsed());
        assert_eq!(asked.load(Relaxed), 2);
    }

    #[test]
    fn a_failed_lookup_is_told_and_not_kept() {
        let (names, asked) = names(AGAIN, |number| match number {
            0 => Err(std::io::Error::other("no such name")),
            1 => Ok(vec![]),
            _ => Ok(vec![LOCAL]),
        });
        let ask = || wait_for(names.clone().addresses("a.test".into(), None));
        assert_eq!(ask().unwrap_err().to_string(), "a.test: no such name");
        assert_eq!(ask().unwrap_err().to_string(), "a.test: the name has no address");
        assert_eq!(ask().unwrap(), [LOCAL]);
        assert_eq!(asked.load(Relaxed), 3);
    }

    #[test]
    fn old_addresses_are_given_out_while_the_name_is_looked_up_again() {
        let other = IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2));
        let (names, asked) = names(AGAIN, move |_| {
            std::thread::sleep(Duration::from_millis(200));
            Ok(vec![other])
        });
        let Some(came) = Instant::now().checked_sub(KEPT * 2) else { return };
        let old = Host { addresses: Some((vec![LOCAL], came)), ..Host::default() };
        lock(&names.0.known).insert("a.test".into(), old);
        let start = Instant::now();
        assert_eq!(wait_for(names.clone().addresses("a.test".into(), None)).unwrap(), [LOCAL]);
        assert!(start.elapsed() < Duration::from_millis(150), "{:?}", start.elapsed());
        // The lookup that this started brings the new ones.
        while wait_for(names.clone().addresses("a.test".into(), None)).unwrap() != [other] {
            assert!(start.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(asked.load(Relaxed), 1);
    }

    #[test]
    fn the_family_that_the_system_put_first_stays_first() {
        let v6 = |last| IpAddr::V6(Ipv6Addr::new(0xfd00, 0, 0, 0, 0, 0, 0, last));
        let v4 = |last| IpAddr::V4(Ipv4Addr::new(10, 0, 0, last));
        let found = vec![v6(1), v4(1), v6(2), v4(2), v6(3)];
        let name = Host { addresses: Some((found.clone(), Instant::now())), ..Host::default() };
        for _ in 0..20 {
            let mut ordered = name.in_new_order();
            assert!(ordered[..3].iter().all(IpAddr::is_ipv6) && ordered[3..].iter().all(IpAddr::is_ipv4));
            ordered.sort();
            assert_eq!(ordered, {
                let mut all = found.clone();
                all.sort();
                all
            });
        }
    }

    #[test]
    fn a_store_finds_the_names_and_the_connections_of_the_one_before() {
        let server = Server::start(|_| Fault::None);
        let (names, asked) = names(AGAIN, |_| Ok(vec![LOCAL]));
        let shared = Arc::new(Shared::new(names).unwrap());
        let object = server.named("store.test");
        let lookups = || {
            let recorder = Arc::new(StoreRecorder::new(Arc::new(EventLog::new(Tier::Counters, 0))));
            let store = store_in(&shared, Some(recorder.clone()));
            let far = ReadRange::part(object.clone(), 50_000..50_010);
            let found = store.read(&[ReadRange::part(object.clone(), 0..10), far]).unwrap();
            assert_eq!(found[1][..], body()[50_000..50_010]);
            // A connection is free for the next request shortly after its answer was read, on an io thread.
            std::thread::sleep(Duration::from_millis(100));
            let timed = recorder.lookup_micros.data().map_or(0, |lookups| lookups.count);
            (recorder.connections.value(), recorder.lookups.value(), timed)
        };
        // The two requests of the first store are open together: a connection each, and one lookup for both.
        assert_eq!(lookups(), (2, 1, 1));
        let opened = server.connections.load(Relaxed);
        assert_eq!([lookups(), lookups()], [(0, 0, 0), (0, 0, 0)]);
        assert_eq!((asked.load(Relaxed), server.requests.load(Relaxed)), (1, 6));
        assert_eq!((server.connections.load(Relaxed), opened), (2, 2));
    }

    #[test]
    fn requests_that_wait_for_a_slot_open_no_connection_once_the_store_ends() {
        for stops in [true, false] {
            let server = Server::start(|_| Fault::Silence);
            let (names, _) = names(AGAIN, |_| Ok(vec![LOCAL]));
            let shared = Arc::new(Shared::new(names).unwrap());
            let recorder = Arc::new(StoreRecorder::new(Arc::new(EventLog::new(Tier::Counters, 0))));
            let store = store_in(&shared, Some(recorder.clone()));
            let object = server.named("store.test");
            let (ended, all) = std::sync::mpsc::channel();
            for _ in 0..50 {
                let ended = ended.clone();
                let read = vec![ReadRange::part(object.clone(), 0..10)];
                store
                    .start(read, vec![None], move |answer| {
                        let _ = ended.send(answer.is_err());
                    })
                    .unwrap();
            }
            drop(ended);
            // Four have a slot each now, and the others wait for one.
            while server.requests.load(Relaxed) < 4 {
                std::thread::yield_now();
            }
            if stops {
                store.stop();
                assert_eq!(all.iter().filter(|failed| *failed).count(), 50);
            } else {
                drop(store);
                assert_eq!(all.iter().count(), 0);
            }
            assert_eq!(recorder.connections.value(), 4, "stops: {stops}");
        }
    }

    /// Says whether a callback was called and whether it is gone.
    struct Callback(Arc<(AtomicBool, AtomicBool)>);

    impl Drop for Callback {
        fn drop(&mut self) {
            self.0.1.store(true, SeqCst);
        }
    }

    #[test]
    fn dropping_a_store_ends_its_requests_without_an_answer_and_waits_for_no_lookup() {
        let server = Server::start(|_| Fault::Silence);
        // A request that waits for its answer, and one that waits for the name of its server.
        let (names, asked) = names(AGAIN, |_| {
            std::thread::sleep(Duration::from_secs(3));
            Ok(vec![LOCAL])
        });
        let shared = Arc::new(Shared::new(names).unwrap());
        let objects: [(Arc<str>, &AtomicU64); 2] =
            [((*server.address).into(), &*server.requests), (server.named("store.test"), &*asked)];
        for (object, under_way) in objects {
            let store = store_in(&shared, None);
            let state = Arc::new((AtomicBool::new(false), AtomicBool::new(false)));
            let callback = Callback(state.clone());
            let done = move |_: Result<(usize, Loaded)>| {
                let Callback(state) = &callback;
                state.0.store(true, SeqCst);
            };
            store.start(vec![ReadRange::part(object, 0..10)], vec![None], done).unwrap();
            while under_way.load(Relaxed) == 0 {
                std::thread::yield_now();
            }
            let start = Instant::now();
            drop(store);
            assert!(start.elapsed() < Duration::from_millis(500), "{:?}", start.elapsed());
            assert_eq!((state.0.load(SeqCst), state.1.load(SeqCst)), (false, true));
        }
    }

    #[test]
    fn a_store_is_not_read_on_a_thread_of_a_runtime() {
        let store = Store::new(1);
        let read = ReadRange::part("http://127.0.0.1:1/a".into(), 0..10);
        let error = wait_for(async { store.read(&[read]).unwrap_err() });
        assert_eq!(error.kind, nautilus_core::ErrorKind::Internal, "{error}");
        assert_eq!(
            wait_for(async { store.list("s3://bucket/folder").unwrap_err() }).kind,
            nautilus_core::ErrorKind::Internal
        );
    }

    #[test]
    fn a_process_keeps_one_client_for_a_server() {
        let shared = Shared::new(Names::of_system()).unwrap();
        let first = shared.server("http://127.0.0.1:1").unwrap();
        assert!(Arc::ptr_eq(&first, &shared.server("http://127.0.0.1:1").unwrap()));
        assert!(!Arc::ptr_eq(&first, &shared.server("http://127.0.0.1:2").unwrap()));
    }

    #[test]
    fn clients_that_nothing_uses_go_when_there_are_too_many() {
        let mut clients: HashMap<usize, Arc<usize>> = (0..CLIENTS - 1).map(|at| (at, Arc::new(at))).collect();
        let used = clients[&7].clone();
        make_room(&mut clients);
        assert_eq!(clients.len(), CLIENTS - 1);
        clients.insert(CLIENTS, Arc::new(0));
        make_room(&mut clients);
        assert_eq!(clients.values().collect::<Vec<_>>(), [&used]);
    }

    #[test]
    fn a_client_is_made_anew_for_other_variables() {
        let of = |variables: &[(&str, &str)]| digest(variables.iter().map(|(name, value)| (name.into(), value.into())));
        let region = ("AWS_REGION", "us-east-2");
        let same = of(&[region, ("https_proxy", "http://proxy:3128"), ("HOME", "/root")]);
        assert_eq!(same, of(&[("HOME", "/home/a"), ("PATH", "/bin"), ("https_proxy", "http://proxy:3128"), region]));
        let others: [&[(&str, &str)]; 4] = [
            &[("AWS_REGION", "eu-west-1"), ("https_proxy", "http://proxy:3128")],
            &[region],
            &[region, ("https_proxy", "http://proxy:3128"), ("SSL_CERT_FILE", "/certs.pem")],
            &[region, ("https_proxy", "http://proxy:3128"), ("AWS_ENDPOINT_URL", "http://minio:9000")],
        ];
        assert!(others.iter().all(|other| of(other) != same));
    }

    #[test]
    fn folders_are_named_without_files() {
        let store = Store::new(1);
        let here = env!("CARGO_MANIFEST_DIR");
        assert_eq!(store.folders(here).unwrap(), ["src"]);
        assert!(store.folders(&format!("{here}/src")).unwrap().is_empty());
        assert!(store.folders("/no/such/folder").is_err() && store.folders("http://h/a").is_err());
    }
}
