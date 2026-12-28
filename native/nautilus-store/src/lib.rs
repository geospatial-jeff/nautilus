// Owner: package 5 (COG and fetching).
//! Byte ranges from HTTP servers and local files.
//!
//! A store is used twice. While datasets are opened, [`Fetch::read`] reads headers and waits for them. During the run
//! the runtime hands over splits with [`Store::start`], which never waits, and gets their bytes on an io thread.
//! Both share the limit on open requests, because a distant store and the memory limit know nothing of who asks.
//!
//! Reads that touch are joined into one request: requests, not bytes, are what a distant store is slow at. What the
//! caller asked for is then a slice of the joined answer, so joining copies nothing.
//!
//! Local files are read by [`Store::read_local`] on the thread that calls it, and no io thread is started for them.
//!
//! **A request that fails for a reason that can pass is sent again,** from its first byte: a server error or a call to
//! slow down (5xx, 408, 429), a connection that fails or ends before the answer is complete, and an answer that brings
//! nothing for `PATIENCE`. The waits between the attempts double, and after `ATTEMPTS` the last failure is the
//! error. Any other refusal, such as 403 or 404, is an error at once. This is done here and not by `object_store`,
//! because its own attempts do not cover a stalled answer, nor one that is cut and has no `ETag`.
//!
//! Only `http://`, `https://` and local files can be read, and only local folders can be listed. Other addresses are
//! refused by name.
//!
//! A store records every request in the [`StoreRecorder`] that it was made with, if it was made with one: here is the
//! one place that sends requests, so nobody else has to count them.

use std::collections::HashMap;
use std::fs::File;
use std::hash::{BuildHasher, RandomState};
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::pin::pin;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use bytes::Bytes;
use futures::future::{Either, select, try_join_all};
use futures::stream::StreamExt;
use nautilus_core::telemetry::{StoreRecorder, Tier};
use nautilus_core::{Error, Fetch, ReadRange, Result};
use object_store::client::{HttpError, HttpErrorKind};
use object_store::http::HttpBuilder;
use object_store::path::Path as Key;
use object_store::{ClientOptions, GetOptions, GetRange, ObjectStore, RetryConfig, RetryError};
use tokio::runtime::Runtime;
use tokio::sync::{Notify, Semaphore};
use tokio::time::{sleep, timeout};

/// Two ranges of an object with at most this many bytes between them are one request. The tiles of a COG have 8 bytes
/// between them. Whoever joins blocks to a split so that they are one request uses the same number.
pub const JOIN_GAP: u64 = 4096;
const IO_THREADS: usize = 2;

/// How long an open request may bring nothing, neither the head of the answer nor more of its body. Object stores
/// answer within a second, or within a few if they are busy.
const PATIENCE: Duration = Duration::from_secs(20);

/// How often a request is sent before it counts as failed. With [`FIRST_WAIT`] doubled each time, a server has about 13
/// seconds to recover, and more if it stalls.
const ATTEMPTS: u32 = 8;
const FIRST_WAIT: Duration = Duration::from_millis(100);

/// What one open request takes in buffers of the connection. Measured with 96 requests of 6 to 12 MB.
pub const BYTES_PER_REQUEST: u64 = 1_500_000;

/// See the crate's documentation. Dropping it ends its threads and every request that is still open.
pub struct Store {
    remote: Arc<Remote>,
    io: OnceLock<Runtime>,
}

struct Remote {
    slots: Semaphore,
    clients: Mutex<HashMap<String, Arc<dyn ObjectStore>>>,
    patience: Duration,
    first_wait: Duration,
    is_stopped: AtomicBool,
    stop: Notify,
    recorder: Option<Arc<StoreRecorder>>,
}

/// One request and which of the caller's reads it answers.
struct Joined {
    object: Arc<str>,
    range: Option<Range<u64>>,
    answers: Vec<usize>,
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
            clients: Mutex::default(),
            patience,
            first_wait,
            is_stopped: AtomicBool::new(false),
            stop: Notify::new(),
            recorder,
        };
        Store { remote: Arc::new(remote), io: OnceLock::new() }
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

    /// Starts to read ranges of remote objects and returns at once. `done` gets the answer on an io thread and must
    /// not wait there. It is dropped without a call if the store is dropped first.
    pub fn start(&self, reads: Vec<ReadRange>, done: impl FnOnce(Result<Vec<Bytes>>) + Send + 'static) -> Result<()> {
        let remote = self.remote.clone();
        self.io()?.spawn(async move { done(remote.read(&reads).await) });
        Ok(())
    }

    /// Makes every read of remote objects return [`Error::cancelled`] at once: those that wait for an answer on other
    /// threads, and all that come later. So the thread that opens a dataset can be called back.
    pub fn stop(&self) {
        self.remote.is_stopped.store(true, SeqCst);
        self.remote.stop.notify_waiters();
    }

    fn io(&self) -> Result<&Runtime> {
        if self.io.get().is_none() {
            let made = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(IO_THREADS)
                .thread_name("nautilus-io")
                .enable_all()
                .build()?;
            // A second caller may have been faster; then this runtime ends here.
            if let Err(spare) = self.io.set(made) {
                spare.shutdown_background();
            }
        }
        self.io.get().ok_or_else(|| Error::internal("no io threads"))
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        if let Some(io) = self.io.take() {
            io.shutdown_timeout(Duration::from_secs(1));
        }
    }
}

impl Fetch for Store {
    fn read(&self, reads: &[ReadRange]) -> Result<Vec<Bytes>> {
        if reads.iter().all(|r| Store::is_local(&r.object)) {
            return self.read_local(reads);
        }
        self.io()?.block_on(self.remote.read(reads))
    }

    fn list(&self, address: &str) -> Result<Vec<(String, u64)>> {
        if !Store::is_local(address) {
            return Err(Error::unsupported(format!("{address}: only local directories can be listed")));
        }
        let path = Path::new(address.strip_prefix("file://").unwrap_or(address));
        let failed = |e: std::io::Error| Error::io(format!("{}: {e}", path.display()));
        let about = path.metadata().map_err(failed)?;
        if !about.is_dir() {
            return Ok(vec![(path.display().to_string(), about.len())]);
        }
        let mut found = vec![];
        for entry in path.read_dir().map_err(failed)? {
            let entry = entry.map_err(failed)?.path();
            // Not the entry's own metadata: that of a link is not that of the file.
            let about = entry.metadata().map_err(failed)?;
            if about.is_file() {
                found.push((entry.display().to_string(), about.len()));
            }
        }
        found.sort();
        Ok(found)
    }

    fn folders(&self, address: &str) -> Result<Vec<String>> {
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

impl Remote {
    /// The client of the server that `object` lies on, and the object's name there.
    fn client(&self, object: &str) -> Result<(Arc<dyn ObjectStore>, Key)> {
        let (scheme, rest) = object.split_once("://").unwrap_or(("", object));
        if !matches!(scheme, "http" | "https") {
            return Err(Error::unsupported(format!("{object}: only http, https and local files can be read")));
        }
        // It would become a part of the name, and a chunk of that name is absent, which reads as cells without data.
        if rest.contains(['?', '#']) {
            return Err(Error::unsupported(format!("{object}: an address with a query, such as a signed one")));
        }
        let (host, name) = rest.split_once('/').unwrap_or((rest, ""));
        let server = format!("{scheme}://{host}");
        let key = Key::from_url_path(name).map_err(|e| Error::invalid(format!("{object}: {e}")))?;
        let mut clients = self.clients.lock().map_err(|_| Error::internal("store"))?;
        if let Some(client) = clients.get(&server) {
            return Ok((client.clone(), key));
        }
        // `Remote::attempt` limits each step of a request, and a large answer may take long as a whole.
        let options = ClientOptions::new().with_allow_http(true).with_timeout_disabled();
        let once = RetryConfig { max_retries: 0, ..RetryConfig::default() };
        let client = HttpBuilder::new().with_url(&server).with_client_options(options).with_retry(once).build();
        let client: Arc<dyn ObjectStore> = Arc::new(client.map_err(|e| Error::io(format!("{server}: {e}")))?);
        clients.insert(server, client.clone());
        Ok((client, key))
    }

    async fn read(&self, reads: &[ReadRange]) -> Result<Vec<Bytes>> {
        // Made before the look at `is_stopped`, so that a stop between the two is not missed.
        let stop = pin!(self.stop.notified());
        if self.is_stopped.load(SeqCst) {
            return Err(Error::cancelled("stopped"));
        }
        let requests = join(reads);
        let answers = pin!(try_join_all(requests.iter().map(|request| self.request(request))));
        let answers = match select(answers, stop).await {
            Either::Left((answers, _)) => answers?,
            Either::Right(_) => return Err(Error::cancelled("stopped")),
        };
        let mut found = vec![Bytes::new(); reads.len()];
        for (request, answer) in requests.iter().zip(answers) {
            for &at in &request.answers {
                found[at] = match (&request.range, &reads[at].range) {
                    (Some(all), Some(part)) => {
                        let place = |byte: u64| ((byte - all.start) as usize).min(answer.len());
                        answer.slice(place(part.start)..place(part.end))
                    }
                    _ => answer.clone(),
                };
            }
        }
        Ok(found)
    }

    /// Sends a request until it is answered. It keeps its slot while it waits, so that a server in trouble does not get
    /// more requests than before.
    async fn request(&self, request: &Joined) -> Result<Bytes> {
        let (client, key) = self.client(&request.object)?;
        let _slot = self.slots.acquire().await.map_err(|_| Error::internal("the store is closed"))?;
        let mut wait = self.first_wait;
        for attempt in 1.. {
            let sent = self.recorder.as_deref().map(Sent::new);
            let answer = self.attempt(&*client, &key, request.range.clone()).await;
            if let Some(sent) = sent {
                sent.ended(&answer);
            }
            let failure = match answer {
                Ok(bytes) => return Ok(bytes),
                Err(failure) => failure,
            };
            if !failure.can_pass {
                return Err(Error::io(format!("{}: {}", request.object, failure.message)));
            }
            if attempt == ATTEMPTS {
                return Err(Error::io(format!("{}: {} ({ATTEMPTS} attempts)", request.object, failure.message)));
            }
            // Between half of the wait and all of it, so that requests that failed together do not come back together.
            // Every `RandomState` has other keys.
            let random = RandomState::new().hash_one(attempt) as u32 as f64 / u32::MAX as f64;
            sleep(wait.mul_f64(0.5 + random / 2.)).await;
            wait *= 2;
            if let Some(recorder) = &self.recorder {
                recorder.repeated.add(1);
                recorder.event(Tier::CountersPlusEvents, "request.repeated", || {
                    let object = (*request.object).into();
                    vec![
                        ("object", object),
                        ("attempt", (attempt as u64 + 1).into()),
                        ("reason", failure.message.into()),
                    ]
                });
            }
        }
        unreachable!("the last attempt returns")
    }

    async fn attempt(
        &self,
        client: &dyn ObjectStore,
        key: &Key,
        range: Option<Range<u64>>,
    ) -> std::result::Result<Bytes, Failure> {
        let stalled = |_| Failure::passing(format!("no answer for {:?}", self.patience));
        let whole = range.is_none();
        let options = GetOptions { range: range.map(GetRange::Bounded), ..GetOptions::default() };
        let answer = match timeout(self.patience, client.get_opts(key, options)).await.map_err(stalled)? {
            Ok(answer) => answer,
            Err(object_store::Error::NotFound { .. }) if whole => return Ok(Bytes::new()),
            // The range begins at the end of the object or beyond it.
            Err(error) if status(&error) == Some(416) => return Ok(Bytes::new()),
            Err(error) => return Err(Failure::of(&error)),
        };
        let size = (answer.range.end - answer.range.start) as usize;
        let mut parts = answer.into_stream();
        let mut all = Bytes::new();
        let mut joined = Vec::new();
        while let Some(part) = timeout(self.patience, parts.next()).await.map_err(stalled)? {
            let part = part.map_err(|error| Failure::of(&error))?;
            if part.len() == size {
                // The usual case for small answers, which need no copy.
                all = part;
            } else {
                joined.reserve_exact(size.saturating_sub(joined.len()));
                joined.extend_from_slice(&part);
            }
        }
        if !joined.is_empty() {
            all = joined.into();
        }
        if all.len() != size {
            return Err(Failure::passing(format!("the answer has {} bytes in place of {size}", all.len())));
        }
        Ok(all)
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

    fn ended(self, answer: &std::result::Result<Bytes, Failure>) {
        self.0.request_micros.observe(self.1.elapsed().as_micros() as u64);
        match answer {
            Ok(bytes) => self.0.bytes_read.add(bytes.len() as u64),
            Err(_) => self.0.failed.add(1),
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

    fn of(error: &object_store::Error) -> Failure {
        let can_pass = match status(error) {
            // 501: the server does not know the request.
            Some(status) => matches!(status, 408 | 429 | 500 | 502..=599),
            // Without a status, no complete answer came. The other kinds say that the request cannot be sent at all.
            None => cause::<HttpError>(error).is_some_and(|error| error.kind() != HttpErrorKind::InvalidRequest),
        };
        Failure { message: error.to_string(), can_pass }
    }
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

/// Reads of one object that touch or nearly touch, as one request each. A range without bytes needs none.
fn join(reads: &[ReadRange]) -> Vec<Joined> {
    let is_empty = |read: &ReadRange| read.range.as_ref().is_some_and(|range| range.is_empty());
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
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use nautilus_core::telemetry::{EventLog, Value};

    use super::*;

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
    }

    fn body() -> Vec<u8> {
        (0..100_000u32).map(|at| (at * 7 % 251) as u8).collect()
    }

    impl Server {
        fn start(fault: impl Fn(u64) -> Fault + Send + Sync + 'static) -> Server {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let address = format!("http://{}/data/x.bin", listener.local_addr().unwrap());
            let (requests, fault) = (Arc::new(AtomicU64::new(0)), Arc::new(fault));
            let counted = requests.clone();
            std::thread::spawn(move || {
                for connection in listener.incoming() {
                    let (counted, fault) = (counted.clone(), fault.clone());
                    std::thread::spawn(move || serve(connection.unwrap(), &counted, &*fault));
                }
            });
            Server { address, requests }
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
            write!(connection, "HTTP/1.1 {status} OK\r\nContent-Length: {}\r\n{place}\r\n", range.len()).unwrap();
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
        for address in ["http://127.0.0.1:1/a.tif?key=1", "s3://bucket/a.tif"] {
            let error = Store::new(1).read(&[whole(address)]).unwrap_err();
            assert_eq!(error.kind, nautilus_core::ErrorKind::Unsupported, "{error}");
        }
    }

    #[test]
    fn requests_are_counted_as_they_are_joined() {
        let remote = |range| ReadRange::part("http://h/a".into(), range);
        let local = ReadRange::part("/a".into(), 0..10);
        assert_eq!(requests(&[remote(0..10), local, remote(10..20), remote(1 << 20..1 << 21), remote(7..7)]), 2);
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
