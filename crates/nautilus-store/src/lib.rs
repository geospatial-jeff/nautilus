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
//! **A store is listed and closed on a thread that belongs to no tokio runtime,** because both wait for the io
//! threads. `done` of [`Store::start`] runs on an io thread, so it must do neither.
//!
//! **A request that fails for a reason that can pass is sent again,** for the bytes that have not arrived, or for all of
//! them if it is for a whole object, whose size the store does not know: a server error or a call to slow down (5xx,
//! 408, 429), a connection that fails or ends before the answer is complete, and an answer that brings nothing for
//! `PATIENCE`. The waits between the attempts double, and after `ATTEMPTS` the last failure is the error. Any other
//! refusal, such as 403 or 404, is an error at once.
//!
//! `http://`, `https://`, `s3://` and local files can be read. Local folders and `s3://` addresses can be listed; an
//! HTTP server has no listing. Other addresses are refused by name.

mod client;
mod coalesce;
mod dns;
mod local;
mod remote;
#[cfg(test)]
mod tests;
mod write;

use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Duration;

use bytes::Bytes;
use nautilus_core::telemetry::StoreRecorder;
use nautilus_core::{BlobWriter, Error, ReadRange, Result, lock};
use tokio::runtime::Handle;
use tokio::sync::Notify;

use client::is_s3;
use remote::{AdaptiveSlots, CLOSING, FIRST_WAIT, Open, PATIENCE, Remote};
use write::StoreWriter;

pub use client::BucketConfig;
pub use coalesce::{JOIN_GAP, requests};

/// What one open request takes in buffers of the connection. Measured with 96 requests of 6 to 12 MB.
pub const BYTES_PER_REQUEST: u64 = 1_500_000;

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

impl Store {
    /// A store that keeps at most `requests` requests open and records nothing.
    pub fn new(requests: usize) -> Store {
        Store::with_recorder(requests, None)
    }

    /// One that records what it does.
    pub fn with_recorder(requests: usize, recorder: Option<Arc<StoreRecorder>>) -> Store {
        Store::with_waits(requests, PATIENCE, FIRST_WAIT, recorder)
    }

    pub(crate) fn with_waits(
        requests: usize,
        patience: Duration,
        first_wait: Duration,
        recorder: Option<Arc<StoreRecorder>>,
    ) -> Store {
        if let Some(recorder) = &recorder {
            recorder.capacity.set(requests.max(1) as u64);
        }
        let remote = Remote {
            slots: AdaptiveSlots::new(requests.max(1)),
            shared: OnceLock::new(),
            servers: Mutex::default(),
            buckets: Mutex::default(),
            bucket_configs: Mutex::default(),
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

    /// Configures explicit S3 client settings (`region`, `anonymous`, `endpoint`) for `bucket`.
    /// Must be called before requests to `bucket` are issued (or replaces any cached client for `bucket`).
    pub fn configure_bucket(&self, bucket: impl Into<String>, config: BucketConfig) {
        let bucket = bucket.into();
        lock(&self.remote.bucket_configs).insert(bucket.clone(), config);
        lock(&self.remote.buckets).remove(&bucket);
    }

    /// Configures explicit S3 settings for multiple buckets at once.
    pub fn configure_buckets(&self, configs: impl IntoIterator<Item = (String, BucketConfig)>) {
        let mut cfgs = lock(&self.remote.bucket_configs);
        let mut cached = lock(&self.remote.buckets);
        for (bucket, config) in configs {
            cached.remove(&bucket);
            cfgs.insert(bucket, config);
        }
    }

    /// Whether an address names a local file.
    pub fn is_local(object: &str) -> bool {
        local::is_local(object)
    }

    /// Reads ranges of local files on this thread.
    pub fn read_local(&self, reads: &[ReadRange]) -> Result<Vec<Bytes>> {
        local::read_local(reads, self.remote.recorder.as_deref())
    }

    /// Reads ranges of local files on this thread, verifying `(size, mtime)` fingerprints against `versions`.
    pub fn read_local_checked(&self, reads: &[ReadRange], versions: &[Option<Arc<str>>]) -> Result<Vec<Loaded>> {
        if reads.len() != versions.len() {
            return Err(Error::invalid(format!(
                "Store::read_local_checked: {} reads with {} versions",
                reads.len(),
                versions.len()
            )));
        }
        local::read_local_checked(reads, versions, self.remote.recorder.as_deref())
    }

    /// Current adaptive concurrency limit (equals initial `requests` unless throttled by `429`/`503`).
    pub fn current_concurrency_limit(&self) -> usize {
        self.remote.slots.current_limit()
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
        if reads.len() != versions.len() {
            return Err(Error::invalid(format!(
                "Store::start: {} reads with {} versions",
                reads.len(),
                versions.len()
            )));
        }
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
        local::list_local(address)
    }

    /// All objects recursively under an address, sorted by name; the object itself if the address is one.
    pub fn list_recursive(&self, address: &str) -> Result<Vec<Listed>> {
        if is_s3(address) {
            return self.remote.to_wait()?.io()?.block_on(self.remote.list_recursive(address));
        }
        if !Store::is_local(address) {
            let message = format!("{address}: only local directories and s3:// addresses can be listed");
            return Err(Error::unsupported(message));
        }
        local::list_local_recursive(address)
    }

    /// The names, not the paths, of the folders directly under a local directory, sorted.
    pub fn folders(&self, address: &str) -> Result<Vec<String>> {
        local::folders_local(address)
    }

    /// Returns a [`BlobWriter`] backed by this store's S3 client pool (and local paths as a secondary backend).
    pub fn writer(&self) -> Arc<dyn BlobWriter> {
        Arc::new(StoreWriter::new(self.remote.clone()))
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        self.close();
    }
}
