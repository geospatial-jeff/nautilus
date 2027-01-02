//! A cache of byte ranges that the processes of a run share: groupcache for headers, and for chunks a cache that each
//! process has for itself.
//!
//! Whoever needs bytes, the planner or the run, asks the [`Cache`] of its own process. What is not there comes from the
//! store, and the process that reads it keeps it. Chunks ([`Cache::start`]) are read by the process that needs them.
//! Headers ([`Fetch::read`]) are needed by all that work on an object, so one process owns the headers of the object
//! and gives them to the others. Which one follows from a hash of the object's name. `DESIGN.md`, "Reading from a
//! distant store", has the reasons.
//!
//! What must not be broken here:
//!
//! - **A process loads a range once, however many ask it at the same time.** Whether it is kept, on its way or neither
//!   is found under one lock, and the bytes are kept under the same lock before those who wait are told.
//! - **All processes of a run have the same owners,** and a process that is asked never asks on. So no two processes
//!   ever wait for each other.
//! - **Another process is a way to be faster and not one to fail.** If it is lost or cannot give what it was asked for,
//!   this one reads from the store itself, and only an error of that is one of the caller.
//! - **The bytes of one object are of one version in the whole run.** The first answer for an object says its version,
//!   and every read after it demands the same one. A value is kept under the version that came with it, so a run finds
//!   what an earlier one has kept only once it has heard from the store that the object is still that version.
//! - **No call but [`Fetch::read`] and [`Cache::close`] waits,** and none of the callbacks that a caller hands in may
//!   wait or call the cache. They run on the thread that brings the bytes: an io thread of the store, the thread that
//!   reads the connection to another process, or, for what is kept, the caller's.
//!
//! A local file is read by each process itself ([`Cache::read_local`]) and never kept: the system does that already.
//!
//! This crate knows no connection. [`Peers`] is the way out to the other processes, and what they say comes in by
//! [`Cache::heard`].

mod kept;

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::channel;
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

use bytes::Bytes;
use nautilus_core::telemetry::StoreRecorder;
use nautilus_core::{BlobWriter, Error, Fetch, ReadRange, Result, lock};
use nautilus_store::{Loaded, Store};
use serde::{Deserialize, Serialize};

pub use kept::Kept;
use kept::{Key, Version};

/// The most bytes that a process reads or holds for others at a time. Whoever asks beyond it waits. One ask that is
/// larger is served alone.
pub const SERVED_BYTES: u64 = 64 << 20;

/// How long [`Cache::close`] waits for callbacks that are running. None of them waits for anything.
const CLOSING: Duration = Duration::from_secs(1);

/// The way out of a cache to those of the other processes.
pub trait Peers: Send + Sync {
    /// Puts a message in line for a process, and does not wait. The process gives it to its [`Cache::heard`]. `held` is
    /// dropped when the bytes are written or never will be, and not before. An error if the process cannot be reached
    /// any more; [`Cache::lost`] is then called as well.
    fn post(&self, process: usize, text: String, bytes: Bytes, held: Box<dyn Send>) -> Result<()>;

    /// Whether this process currently has a peer link to `process`. Defaults to `true` (full mesh).
    fn has(&self, _process: usize) -> bool {
        true
    }
}

/// The cache of one process for one run. A clone is the same cache.
#[derive(Clone)]
pub struct Cache(Arc<Inner>);

struct Inner {
    store: Store,
    kept: Arc<Kept>,
    /// The number of this run in this process, for [`Version::Run`].
    run: u64,
    /// The number of this process in the run.
    process: usize,
    /// How many the run has.
    processes: usize,
    /// `None` in a run on one process.
    peers: Option<Box<dyn Peers>>,
    state: Mutex<State>,
    serving: Mutex<Serving>,
    calls: Mutex<Calls>,
    /// Told when the last call has ended.
    calm: Condvar,
}

#[derive(Default)]
struct State {
    /// The version of each object, once an answer or a listing has said it.
    versions: HashMap<Arc<str>, Arc<str>>,
    /// What is on its way, and who waits for it.
    loads: HashMap<Key, Vec<Waiter>>,
    /// What other processes were asked for and have not answered, by the number of the ask.
    asked: HashMap<u64, Asked>,
    asks: u64,
    /// The processes that cannot be asked any more.
    lost: Vec<usize>,
    is_stopped: bool,
}

struct Asked {
    process: usize,
    /// `None` for those that were answered.
    missing: Vec<Option<(Key, ReadRange)>>,
}

/// The asks of other processes.
#[derive(Default)]
struct Serving {
    line: VecDeque<Ask>,
    /// What those cost that are being served.
    used: u64,
    /// Somebody takes asks out of the line, and nobody else has to.
    is_admitting: bool,
}

struct Ask {
    process: usize,
    call: u64,
    parts: Vec<Part>,
}

impl Ask {
    fn cost(&self) -> u64 {
        self.parts.iter().fold(0, |sum, part| sum.saturating_add(part.size))
    }
}

/// Calls that are inside the cache, so that it can be closed after them.
#[derive(Default)]
struct Calls {
    count: usize,
    is_closed: bool,
}

/// What two caches say to each other. The bytes travel beside the text.
#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Word {
    /// Asks for ranges, which come one by one as they are there.
    Ask {
        /// The number of the ask in the process that asks.
        call: u64,
        parts: Vec<Part>,
    },
    /// The bytes of one part.
    Found { call: u64, part: usize, version: Option<Arc<str>> },
    /// The parts that have not been answered will not be.
    Failed { call: u64 },
}

/// A [`ReadRange`] and the version that its object must have.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Part {
    object: Arc<str>,
    range: Option<Range<u64>>,
    size: u64,
    version: Option<Arc<str>>,
}

/// Takes the reads of a call as they come. After an error it is not called again.
type Take = Box<dyn FnMut(usize, Result<Loaded>) + Send>;

struct Call(Mutex<Option<Take>>);

impl Call {
    fn new(take: impl FnMut(usize, Result<Loaded>) + Send + 'static) -> Arc<Call> {
        Arc::new(Call(Mutex::new(Some(Box::new(take)))))
    }

    fn answer(&self, at: usize, loaded: Result<Loaded>) {
        let mut take = lock(&self.0);
        let is_last = loaded.is_err();
        if let Some(take) = &mut *take {
            take(at, loaded);
        }
        let ended = if is_last { take.take() } else { None };
        drop(take);
        drop(ended);
    }
}

/// One read of a call that waits for bytes.
struct Waiter {
    call: Arc<Call>,
    at: usize,
}

/// The blocks of a call of [`Cache::start`] until all their reads are there.
struct Blocks {
    /// Of each block how many reads are missing, and those that are there.
    waiting: Vec<(usize, Vec<Bytes>)>,
    /// Reads of one block.
    each: usize,
}

impl Blocks {
    fn new(blocks: usize, reads: usize) -> Blocks {
        assert!(
            (blocks == 0 && reads == 0) || (blocks > 0 && reads > 0 && reads.is_multiple_of(blocks)),
            "Blocks::new: {reads} reads cannot divide evenly among {blocks} blocks"
        );
        let each = reads.checked_div(blocks).unwrap_or(0);
        Blocks { waiting: vec![(each, vec![Bytes::new(); each]); blocks], each }
    }

    /// Takes the bytes of a read, and returns the block that is complete with it.
    fn add(&mut self, read: usize, bytes: Bytes) -> Option<(usize, Vec<Bytes>)> {
        let block = read / self.each;
        let (missing, there) = &mut self.waiting[block];
        there[read % self.each] = bytes;
        *missing -= 1;
        (*missing == 0).then(|| (block, std::mem::take(there)))
    }
}

impl Cache {
    /// The cache of the only process of a run. It keeps nothing: there is no later run, and nearly nothing is asked for
    /// twice in one.
    pub fn alone(store: Store) -> Cache {
        Cache::new(store, Arc::new(Kept::new(0)), 0, 1, None)
    }

    /// The cache of process `process` of a run on `processes`. `kept` is what the process keeps from run to run.
    pub fn shared(store: Store, kept: Arc<Kept>, process: usize, processes: usize, peers: Box<dyn Peers>) -> Cache {
        Cache::new(store, kept, process, processes, Some(peers))
    }

    fn new(store: Store, kept: Arc<Kept>, process: usize, processes: usize, peers: Option<Box<dyn Peers>>) -> Cache {
        static RUNS: AtomicU64 = AtomicU64::new(0);
        Cache(Arc::new(Inner {
            store,
            kept,
            run: RUNS.fetch_add(1, Relaxed),
            process,
            processes,
            peers,
            state: Mutex::default(),
            serving: Mutex::default(),
            calls: Mutex::default(),
            calm: Condvar::new(),
        }))
    }

    /// Starts to get chunks of remote objects, from the store if this process has not kept them. `reads` are those of `blocks` blocks, one block after the other and the
    /// same number for each. `done` gets the number of each block and its bytes when the last of them is there, in any
    /// order of the blocks; or an error, and then nothing more. It is dropped, whatever it has got, if the cache is
    /// closed first.
    pub fn start(
        &self,
        reads: &[ReadRange],
        blocks: usize,
        mut done: impl FnMut(Result<(usize, Vec<Bytes>)>) + Send + 'static,
    ) {
        let mut blocks = Blocks::new(blocks, reads.len());
        let call = Call::new(move |read, loaded: Result<Loaded>| match loaded {
            Ok(loaded) => {
                if let Some(block) = blocks.add(read, loaded.bytes) {
                    done(Ok(block));
                }
            }
            Err(error) => done(Err(error)),
        });
        self.0.get(reads.iter().map(|read| (read.clone(), None)).collect(), &call, false);
    }

    /// Whether an object is a local file, for [`read_local`](Cache::read_local).
    pub fn is_local(object: &str) -> bool {
        Store::is_local(object)
    }

    /// Reads ranges of local files on this thread, verifying `(size, mtime)` fingerprints against previously seen
    /// versions so local files modified between planning and reading are rejected cleanly.
    pub fn read_local(&self, reads: &[ReadRange]) -> Result<Vec<Bytes>> {
        let expected: Vec<Option<Arc<str>>> = {
            let state = lock(&self.0.state);
            reads
                .iter()
                .map(|r| {
                    let key = r.object.strip_prefix("file://").unwrap_or(&r.object);
                    state.versions.get(key).or_else(|| state.versions.get(&r.object)).cloned()
                })
                .collect()
        };
        let loaded = self.0.store.read_local_checked(reads, &expected)?;
        {
            let mut state = lock(&self.0.state);
            for (read, item) in reads.iter().zip(&loaded) {
                let Some(ver) = &item.version else { continue };
                let key: Arc<str> = read.object.strip_prefix("file://").unwrap_or(&read.object).into();
                if let Some(prev) = state.versions.get(&key) {
                    if prev != ver {
                        return Err(Error::io(format!("{key}: the file was modified while it was read")));
                    }
                } else {
                    state.versions.insert(key, ver.clone());
                }
            }
        }
        Ok(loaded.into_iter().map(|item| item.bytes).collect())
    }

    /// The versions of the remote objects that this process knows by now, for [`learn`](Cache::learn) in another.
    /// Local file `(size, mtime)` fingerprints stay per-process so replicated local copies with different timestamps
    /// on separate machines are checked locally rather than across hosts.
    pub fn versions(&self) -> Vec<(Arc<str>, Arc<str>)> {
        let state = lock(&self.0.state);
        state
            .versions
            .iter()
            .filter(|(object, _)| !Store::is_local(object))
            .map(|(object, version)| (object.clone(), version.clone()))
            .collect()
    }

    /// Takes over what another process of the run knows.
    pub fn learn(&self, versions: Vec<(Arc<str>, Arc<str>)>) {
        lock(&self.0.state).versions.extend(versions);
    }

    /// Takes in what the cache of process `from` has posted. An error if it is no message of a cache; the process is
    /// then to be given up as [`lost`](Cache::lost).
    pub fn heard(&self, from: usize, text: &str, bytes: Bytes) -> Result<()> {
        let word = serde_json::from_str(text);
        let word = word.map_err(|e| Error::internal(format!("a cache said what this version does not read: {e}")))?;
        self.0.heard(from, word, bytes);
        Ok(())
    }

    /// Process `process` cannot be reached any more: what it was asked for is read from the store, and so are
    /// all headers that it owns.
    pub fn lost(&self, process: usize) {
        self.0.lost(process);
    }

    /// Ends every read that is under way, and every one that comes later, with an error of kind `Cancelled`.
    pub fn stop(&self) {
        let waiting = {
            let mut state = lock(&self.0.state);
            state.is_stopped = true;
            state.asked.clear();
            std::mem::take(&mut state.loads)
        };
        self.0.store.stop();
        for Waiter { call, at } in waiting.into_values().flatten() {
            call.answer(at, Err(Error::cancelled("stopped")));
        }
    }

    /// Ends every read that is under way without an answer, and waits until nothing of the caller is left in here: no
    /// callback runs, and all are dropped. What comes later is dropped at once.
    pub fn close(&self) {
        lock(&self.0.calls).is_closed = true;
        self.0.store.close();
        let calls = lock(&self.0.calls);
        drop(self.0.calm.wait_timeout_while(calls, CLOSING, |calls| calls.count > 0));
        let left = {
            let mut state = lock(&self.0.state);
            state.asked.clear();
            std::mem::take(&mut state.loads)
        };
        // A waiter that is dropped may give back its room, for which it locks `serving`: so not in one statement.
        let line = std::mem::take(&mut lock(&self.0.serving).line);
        drop((left, line));
    }

    /// Counts the time of a call as time that the planner waited.
    fn timed<T>(&self, call: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let answer = call();
        self.0.record(|recorder| recorder.plan_wait_nanos.add(start.elapsed().as_nanos() as u64));
        answer
    }

    fn read_and_wait(&self, reads: &[ReadRange]) -> Result<Vec<Bytes>> {
        if reads.iter().all(|read| Store::is_local(&read.object)) {
            return self.read_local(reads);
        }
        let (tell, told) = channel();
        // Nobody listens any more after an error.
        let call = Call::new(move |read, loaded| drop(tell.send((read, loaded))));
        self.0.get(reads.iter().map(|read| (read.clone(), None)).collect(), &call, true);
        // Without this one, the channel ends when the cache is closed.
        drop(call);
        let mut found = vec![Bytes::new(); reads.len()];
        for _ in reads {
            let (read, loaded) = told.recv().map_err(|_| Error::cancelled("the cache was closed"))?;
            found[read] = loaded?.bytes;
        }
        Ok(found)
    }
}

impl Fetch for Cache {
    /// Gets headers, from the process that owns them if this one has not kept them.
    fn read(&self, reads: &[ReadRange]) -> Result<Vec<Bytes>> {
        self.timed(|| self.read_and_wait(reads))
    }

    fn list(&self, address: &str) -> Result<Vec<(String, u64)>> {
        let found = self.timed(|| self.0.store.list(address))?;
        let versions = found.iter().filter_map(|listed| Some((listed.name.as_str().into(), listed.version.clone()?)));
        self.learn(versions.collect());
        Ok(found.into_iter().map(|listed| (listed.name, listed.size)).collect())
    }

    fn list_recursive(&self, address: &str) -> Result<Vec<(String, u64)>> {
        let found = self.timed(|| self.0.store.list_recursive(address))?;
        let versions = found.iter().filter_map(|listed| Some((listed.name.as_str().into(), listed.version.clone()?)));
        self.learn(versions.collect());
        Ok(found.into_iter().map(|listed| (listed.name, listed.size)).collect())
    }

    fn folders(&self, address: &str) -> Result<Vec<String>> {
        self.timed(|| self.0.store.folders(address))
    }

    fn writer(&self) -> Arc<dyn BlobWriter> {
        self.0.store.writer()
    }
}

/// A call that is inside the cache.
struct Entered<'a>(&'a Inner);

impl Drop for Entered<'_> {
    fn drop(&mut self) {
        let mut calls = lock(&self.0.calls);
        calls.count -= 1;
        if calls.count == 0 {
            self.0.calm.notify_all();
        }
    }
}

/// What the store was asked for and has not brought yet. If it is dropped before the last of it has come, because a
/// thread of the store has panicked, those who wait get an error and do not wait for ever.
struct Missing {
    inner: Weak<Inner>,
    keys: Vec<Option<Key>>,
}

impl Missing {
    fn loaded(&mut self, at: usize, loaded: Loaded) {
        let Some(inner) = self.inner.upgrade() else { return };
        let Some(_entered) = inner.enter() else { return };
        if let Some(key) = self.keys[at].take() {
            inner.loaded(key, loaded, true);
        }
    }

    fn failed(&mut self, error: &Error) {
        let Some(inner) = self.inner.upgrade() else { return };
        let Some(_entered) = inner.enter() else { return };
        self.keys.iter_mut().filter_map(Option::take).for_each(|key| inner.failed(&key, error));
    }
}

impl Drop for Missing {
    fn drop(&mut self) {
        if self.keys.iter().any(Option::is_some) {
            self.failed(&Error::internal("a request to the store ended without an answer"));
        }
    }
}

/// Bytes of [`SERVED_BYTES`] that one part of an ask has, until it is written or given up.
struct Room {
    inner: Weak<Inner>,
    bytes: u64,
}

impl Drop for Room {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.upgrade() {
            let mut serving = lock(&inner.serving);
            serving.used = serving.used.saturating_sub(self.bytes);
            drop(serving);
            inner.admit();
        }
    }
}

impl Inner {
    /// `None` once the cache is closed.
    fn enter(&self) -> Option<Entered<'_>> {
        let mut calls = lock(&self.calls);
        if calls.is_closed {
            return None;
        }
        calls.count += 1;
        Some(Entered(self))
    }

    /// The process that owns the headers of an object. Every process finds the same one.
    fn owner(&self, object: &str) -> usize {
        let mut hasher = DefaultHasher::new();
        object.hash(&mut hasher);
        (hasher.finish() % self.processes as u64) as usize
    }

    fn record(&self, what: impl FnOnce(&StoreRecorder)) {
        if let Some(recorder) = self.store.recorder() {
            what(recorder);
        }
    }

    /// Answers `call` with each of these reads, now or later. The version beside a read is the one that whoever asks
    /// demands; without it, it is the one that this process knows. `may_ask` allows to ask the owner.
    fn get(self: &Arc<Self>, reads: Vec<(ReadRange, Option<Arc<str>>)>, call: &Arc<Call>, may_ask: bool) {
        let Some(_entered) = self.enter() else { return };
        let count = reads.len() as u64;
        let (mut there, mut own, mut of_others) = (vec![], vec![], BTreeMap::<usize, Vec<_>>::new());
        let mut state = lock(&self.state);
        if state.is_stopped {
            drop(state);
            return call.answer(0, Err(Error::cancelled("stopped")));
        }
        for (at, (read, version)) in reads.into_iter().enumerate() {
            let version = version.or_else(|| state.versions.get(&read.object).cloned());
            let version = version.map_or(Version::Run(self.run), Version::Known);
            let key = Key { object: read.object.clone(), version, range: read.range.clone() };
            if let Some(loaded) = self.kept.get(&key) {
                there.push((at, loaded));
                continue;
            }
            let waiter = Waiter { call: call.clone(), at };
            match state.loads.entry(key.clone()) {
                Entry::Occupied(mut load) => {
                    load.get_mut().push(waiter);
                    continue;
                }
                Entry::Vacant(load) => load.insert(vec![waiter]),
            };
            let owner = self.owner(&read.object);
            let target = if owner == self.process {
                None
            } else if self.peers.as_ref().is_some_and(|peers| peers.has(owner)) {
                Some(owner)
            } else if self.process != 0 && self.peers.as_ref().is_some_and(|peers| peers.has(0)) {
                // Star-hub relay: ask process 0 (connected to all workers) so headers cross the store only once.
                Some(0)
            } else {
                None
            };
            if let Some(target) = target.filter(|target| may_ask && !state.lost.contains(target)) {
                of_others.entry(target).or_default().push((key, read));
            } else {
                own.push((key, read));
            }
        }
        drop(state);
        self.record(|recorder| {
            recorder.cache_gets.add(count);
            recorder.cache_hits.add(there.len() as u64);
        });
        for (at, loaded) in there {
            call.answer(at, Ok(loaded));
        }
        self.load(own);
        for (owner, wanted) in of_others {
            self.ask(owner, wanted);
        }
    }

    /// Reads from the store. All in one call, so that it joins neighbours into one request.
    fn load(self: &Arc<Self>, wanted: Vec<(Key, ReadRange)>) {
        if wanted.is_empty() {
            return;
        }
        let (keys, reads): (Vec<_>, Vec<_>) = wanted.into_iter().unzip();
        let known = |key: &Key| if let Version::Known(version) = &key.version { Some(version.clone()) } else { None };
        let versions = keys.iter().map(known).collect();
        let mut missing = Missing { inner: Arc::downgrade(self), keys: keys.iter().cloned().map(Some).collect() };
        let done = move |read: Result<(usize, Loaded)>| match read {
            Ok((at, loaded)) => missing.loaded(at, loaded),
            Err(error) => missing.failed(&error),
        };
        if let Err(error) = self.store.start(reads, versions, done) {
            keys.iter().for_each(|key| self.failed(key, &error));
        }
    }

    /// Asks another process.
    fn ask(self: &Arc<Self>, process: usize, wanted: Vec<(Key, ReadRange)>) {
        let part = |(key, read): &(Key, ReadRange)| Part {
            object: read.object.clone(),
            range: read.range.clone(),
            size: read.size,
            version: if let Version::Known(version) = &key.version { Some(version.clone()) } else { None },
        };
        let (count, parts) = (wanted.len() as u64, wanted.iter().map(part).collect());
        let call = {
            let mut state = lock(&self.state);
            // It may have been lost since the look at it, and is then not said to be lost once more.
            if state.lost.contains(&process) {
                drop(state);
                return self.load(wanted);
            }
            state.asks += 1;
            let (call, missing) = (state.asks, wanted.into_iter().map(Some).collect());
            state.asked.insert(call, Asked { process, missing });
            call
        };
        self.record(|recorder| recorder.cache_peer_loads.add(count));
        if self.post(process, &Word::Ask { call, parts }, Bytes::new(), Box::new(())).is_err() {
            self.not_given(call);
        }
    }

    fn post(&self, process: usize, word: &Word, bytes: Bytes, held: Box<dyn Send>) -> Result<()> {
        let text = serde_json::to_string(word).map_err(|e| Error::internal(e.to_string()))?;
        let peers = self.peers.as_ref().ok_or_else(|| Error::internal("a cache without others has asked one"))?;
        peers.post(process, text, bytes, held)
    }

    fn heard(self: &Arc<Self>, from: usize, word: Word, bytes: Bytes) {
        let Some(_entered) = self.enter() else { return };
        match word {
            Word::Ask { call, parts } => {
                lock(&self.serving).line.push_back(Ask { process: from, call, parts });
                self.admit();
            }
            Word::Found { call, part, version } => {
                let found = {
                    let mut state = lock(&self.state);
                    // An ask that was given up is not there any more.
                    let asked = state.asked.get_mut(&call).filter(|asked| asked.process == from);
                    let found = asked.and_then(|asked| asked.missing.get_mut(part)?.take());
                    if state.asked.get(&call).is_some_and(|asked| asked.missing.iter().all(Option::is_none)) {
                        state.asked.remove(&call);
                    }
                    found
                };
                if let Some((key, _)) = found {
                    self.record(|recorder| recorder.cache_peer_bytes.add(bytes.len() as u64));
                    self.loaded(key, Loaded { bytes, version }, false);
                }
            }
            Word::Failed { call } => self.not_given(call),
        }
    }

    /// Reads from the store what is left of an ask that another process will not answer.
    fn not_given(self: &Arc<Self>, call: u64) {
        let Some(asked) = lock(&self.state).asked.remove(&call) else { return };
        let wanted: Vec<_> = asked.missing.into_iter().flatten().collect();
        self.record(|recorder| recorder.cache_peer_errors.add(wanted.len() as u64));
        self.load(wanted);
    }

    fn lost(self: &Arc<Self>, process: usize) {
        let Some(_entered) = self.enter() else { return };
        let calls: Vec<_> = {
            let mut state = lock(&self.state);
            if !state.lost.contains(&process) {
                state.lost.push(process);
            }
            state.asked.iter().filter(|(_, asked)| asked.process == process).map(|(call, _)| *call).collect()
        };
        calls.into_iter().for_each(|call| self.not_given(call));
    }

    /// Gives bytes that have come to all who wait for them, and keeps them if they are from the store. What another
    /// process gave is kept there, and this one needs it only once in a run.
    fn loaded(&self, key: Key, loaded: Loaded, is_from_store: bool) {
        let mut state = lock(&self.state);
        if let Some(version) = &loaded.version {
            let known = state.versions.entry(key.object.clone()).or_insert_with(|| version.clone());
            // Two reads that knew no version were under way together.
            if *known != *version {
                drop(state);
                let replaced = Error::io(format!("{}: the object was replaced while it was read", key.object));
                return self.failed(&key, &replaced);
            }
        }
        let waiters = state.loads.remove(&key).unwrap_or_default();
        // Whoever asks from now on knows the version.
        let version = loaded.version.clone().map_or(key.version, Version::Known);
        if is_from_store {
            self.kept.add(Key { version, ..key }, loaded.clone());
        }
        drop(state);
        self.record(|recorder| recorder.cache_bytes.set(self.kept.bytes()));
        for Waiter { call, at } in waiters {
            call.answer(at, Ok(loaded.clone()));
        }
    }

    fn failed(&self, key: &Key, error: &Error) {
        let waiters = lock(&self.state).loads.remove(key).unwrap_or_default();
        for Waiter { call, at } in waiters {
            call.answer(at, Err(error.clone()));
        }
    }

    /// Serves the asks in line for which there is room. A part that is served gives back its room, which can happen
    /// inside of this, so whoever is here already goes on in place of the second.
    fn admit(self: &Arc<Self>) {
        let Some(_entered) = self.enter() else { return };
        {
            let mut serving = lock(&self.serving);
            if serving.is_admitting {
                return;
            }
            serving.is_admitting = true;
        }
        struct Admitting<'a>(&'a Inner);
        impl Drop for Admitting<'_> {
            fn drop(&mut self) {
                lock(&self.0.serving).is_admitting = false;
            }
        }
        let _guard = Admitting(self);
        loop {
            let ask = {
                let mut serving = lock(&self.serving);
                let Some(ask) = serving.line.front() else { break };
                let cost = ask.cost();
                if serving.used > 0 && serving.used.saturating_add(cost) > SERVED_BYTES {
                    break;
                }
                serving.used = serving.used.saturating_add(cost);
                serving.line.pop_front()
            };
            let Some(ask) = ask else { break };
            self.serve(ask);
        }
    }

    /// Gives another process what it has asked for, each part as soon as it is there.
    fn serve(self: &Arc<Self>, Ask { process, call, parts }: Ask) {
        let room = |part: &Part| Some(Room { inner: Arc::downgrade(self), bytes: part.size });
        let (inner, mut rooms) = (Arc::downgrade(self), parts.iter().map(room).collect::<Vec<_>>());
        let answer = Call::new(move |part, loaded: Result<Loaded>| {
            let Some(inner) = inner.upgrade() else { return };
            // A process that is gone needs no answer.
            let _ = match loaded {
                Ok(Loaded { bytes, version }) => {
                    let word = Word::Found { call, part, version };
                    inner.post(process, &word, bytes, Box::new(rooms[part].take()))
                }
                // Why is of no use there: whoever asked finds the same error when it reads for itself, or none.
                Err(_) => inner.post(process, &Word::Failed { call }, Bytes::new(), Box::new(())),
            };
        });
        let read = |Part { object, range, size, version }| (ReadRange { object, range, size }, version);
        // Process 0 relays cache asks for unconnected workers to the object's owner (worker -> 0 -> owner; strictly
        // acyclic because workers never forward).
        self.get(parts.into_iter().map(read).collect(), &answer, self.process == 0);
    }
}
