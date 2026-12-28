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
//! Not built yet: object stores other than plain HTTP, a timeout for an answer that stalls, and listing over HTTP.
//! `object_store` repeats a request that failed with a server error.

use std::collections::HashMap;
use std::fs::File;
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use bytes::Bytes;
use futures::future::try_join_all;
use nautilus_core::{Error, Fetch, ReadRange, Result};
use object_store::{ClientOptions, ObjectStore, ObjectStoreExt, http::HttpBuilder, path::Path as Key};
use tokio::runtime::Runtime;
use tokio::sync::Semaphore;

/// Two ranges of an object with at most this many bytes between them are one request. The tiles of a COG have 8 bytes
/// between them.
const JOIN_GAP: u64 = 4096;
const IO_THREADS: usize = 2;

/// What one open request takes in buffers of the connection. Measured with 96 requests of 6 to 12 MB.
pub const BYTES_PER_REQUEST: u64 = 1_500_000;

/// What a store has done, for the report.
#[derive(Clone, Copy, Debug, Default)]
pub struct Traffic {
    /// Requests sent, after joining. Local reads do not count.
    pub requests: u64,
    /// Bytes received or read.
    pub bytes: u64,
}

/// See the crate's documentation. Dropping it ends its threads and every request that is still open.
pub struct Store {
    remote: Arc<Remote>,
    io: OnceLock<Runtime>,
    bytes_read: AtomicU64,
}

struct Remote {
    slots: Semaphore,
    clients: Mutex<HashMap<String, Arc<dyn ObjectStore>>>,
    requests: AtomicU64,
    bytes: AtomicU64,
}

/// One request and which of the caller's reads it answers.
struct Joined {
    object: Arc<str>,
    range: Option<Range<u64>>,
    answers: Vec<usize>,
}

impl Store {
    /// A store that keeps at most `requests` requests open.
    pub fn new(requests: usize) -> Store {
        let remote = Remote {
            slots: Semaphore::new(requests.max(1)),
            clients: Mutex::default(),
            requests: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
        };
        Store { remote: Arc::new(remote), io: OnceLock::new(), bytes_read: AtomicU64::new(0) }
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
            self.bytes_read.fetch_add(bytes.len() as u64, Relaxed);
            answers.push(Bytes::from(bytes));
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

    /// What has been read so far.
    pub fn traffic(&self) -> Traffic {
        Traffic {
            requests: self.remote.requests.load(Relaxed),
            bytes: self.remote.bytes.load(Relaxed) + self.bytes_read.load(Relaxed),
        }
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
}

impl Remote {
    /// The client of the server that `object` lies on, and the object's name there.
    fn client(&self, object: &str) -> Result<(Arc<dyn ObjectStore>, Key)> {
        let (scheme, rest) = object.split_once("://").unwrap_or(("", object));
        if !matches!(scheme, "http" | "https") {
            return Err(Error::unsupported(format!("{object}: only http, https and local files can be read")));
        }
        let (host, name) = rest.split_once('/').unwrap_or((rest, ""));
        let server = format!("{scheme}://{host}");
        let key = Key::from_url_path(name).map_err(|e| Error::invalid(format!("{object}: {e}")))?;
        let mut clients = self.clients.lock().map_err(|_| Error::internal("store"))?;
        if let Some(client) = clients.get(&server) {
            return Ok((client.clone(), key));
        }
        let options = ClientOptions::new().with_allow_http(true).with_timeout(Duration::from_secs(300));
        let client = HttpBuilder::new().with_url(&server).with_client_options(options).build();
        let client: Arc<dyn ObjectStore> = Arc::new(client.map_err(|e| Error::io(format!("{server}: {e}")))?);
        clients.insert(server, client.clone());
        Ok((client, key))
    }

    async fn read(&self, reads: &[ReadRange]) -> Result<Vec<Bytes>> {
        let requests = join(reads);
        let answers = try_join_all(requests.iter().map(|request| self.request(request))).await?;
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

    async fn request(&self, request: &Joined) -> Result<Bytes> {
        let (client, key) = self.client(&request.object)?;
        let _slot = self.slots.acquire().await.map_err(|_| Error::internal("the store is closed"))?;
        self.requests.fetch_add(1, Relaxed);
        let failed = |e: object_store::Error| Error::io(format!("{}: {e}", request.object));
        let bytes = match &request.range {
            Some(range) => client.get_range(&key, range.clone()).await.map_err(failed)?,
            None => match client.get(&key).await {
                Ok(answer) => answer.bytes().await.map_err(failed)?,
                Err(object_store::Error::NotFound { .. }) => Bytes::new(),
                Err(e) => return Err(failed(e)),
            },
        };
        self.bytes.fetch_add(bytes.len() as u64, Relaxed);
        Ok(bytes)
    }
}

/// Reads of one object that touch or nearly touch, as one request each.
fn join(reads: &[ReadRange]) -> Vec<Joined> {
    let mut order: Vec<usize> = (0..reads.len()).collect();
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
}
