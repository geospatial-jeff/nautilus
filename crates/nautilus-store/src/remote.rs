//! Remote HTTP/S3 range reads, listing, retries, and cancellation.

use std::collections::HashMap;
use std::future::poll_fn;
use std::hash::{BuildHasher, RandomState};
use std::ops::Range;
use std::pin::pin;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::task::Poll;
use std::time::{Duration, Instant};

use bytes::Bytes;
use futures::future::try_join_all;
use futures::stream::StreamExt;
use nautilus_core::telemetry::{StoreRecorder, Tier};
use nautilus_core::{Error, ReadRange, Result, lock};
use object_store::aws::AmazonS3;
use object_store::client::{HttpError, HttpErrorKind};
use object_store::list::{PaginatedListOptions, PaginatedListResult, PaginatedListStore};
use object_store::path::Path as Key;
use object_store::{GetOptions, GetRange, ObjectStore, RetryError};
use tokio::runtime::Handle;
use tokio::sync::Notify;
use tokio::time::{sleep, sleep_until, timeout};

use crate::client::{BucketConfig, Shared, in_bucket, is_s3, meta_version};
use crate::coalesce::{Arriving, Joined, is_empty, join_with_versions};
use crate::dns::ASKING;
use crate::{Listed, Loaded};

/// How long an open request may bring nothing, neither the head of the answer nor more of its body. Object stores
/// answer within a second, or within a few if they are busy.
pub(crate) const PATIENCE: Duration = Duration::from_secs(20);

/// How often a request is sent before it counts as failed. With [`FIRST_WAIT`] doubled each time and each wait
/// shortened by up to half, a server has between 6 and 13 seconds to recover, and more if it stalls.
pub(crate) const ATTEMPTS: u32 = 8;
/// Bounded attempts when AWS IAM/IMDS/Pod-Identity credential retrieval itself fails, preventing ~170s hangs.
pub(crate) const CREDENTIAL_ATTEMPTS: u32 = 2;
pub(crate) const FIRST_WAIT: Duration = Duration::from_millis(100);

/// How long dropping a store waits for its open requests to end. They end at their next step on an io thread.
pub(crate) const CLOSING: Duration = Duration::from_secs(1);

/// Per-store AIMD concurrency limiter: starts at `max_capacity`, halves on HTTP `429`/`503` (debounced so one burst
/// does not collapse immediately to 1) with a brief shared cooldown, and recovers additively after a full window of
/// clean responses.
pub(crate) struct AdaptiveSlots {
    max_capacity: usize,
    state: Mutex<SlotState>,
    notify: Notify,
}

struct SlotState {
    limit: usize,
    in_flight: usize,
    success_streak: usize,
    last_throttle: Option<Instant>,
    cooldown_until: Option<Instant>,
}

pub(crate) struct AdaptivePermit<'a> {
    slots: &'a AdaptiveSlots,
}

impl Drop for AdaptivePermit<'_> {
    fn drop(&mut self) {
        {
            let mut state = lock(&self.slots.state);
            state.in_flight = state.in_flight.saturating_sub(1);
        }
        self.slots.notify.notify_one();
    }
}

impl AdaptiveSlots {
    pub(crate) fn new(max_capacity: usize) -> Self {
        let cap = max_capacity.max(1);
        AdaptiveSlots {
            max_capacity: cap,
            state: Mutex::new(SlotState {
                limit: cap,
                in_flight: 0,
                success_streak: 0,
                last_throttle: None,
                cooldown_until: None,
            }),
            notify: Notify::new(),
        }
    }

    pub(crate) fn current_limit(&self) -> usize {
        lock(&self.state).limit
    }

    pub(crate) async fn acquire(&self) -> std::result::Result<AdaptivePermit<'_>, ()> {
        loop {
            let mut notified = pin!(self.notify.notified());
            notified.as_mut().enable();
            let wait_until = {
                let mut state = lock(&self.state);
                let now = Instant::now();
                if let Some(until) = state.cooldown_until
                    && now < until
                {
                    Some(until)
                } else if state.in_flight < state.limit {
                    state.in_flight += 1;
                    return Ok(AdaptivePermit { slots: self });
                } else {
                    None
                }
            };
            if let Some(until) = wait_until {
                sleep_until(until.into()).await;
            } else {
                notified.await;
            }
        }
    }

    pub(crate) fn on_throttle(&self, debounce: Duration, cooldown: Duration, recorder: Option<&StoreRecorder>) {
        let (cut, new_limit) = {
            let mut state = lock(&self.state);
            let now = Instant::now();
            let should_cut = state.last_throttle.is_none_or(|last| now.duration_since(last) >= debounce);
            let cut = if should_cut {
                let old_limit = state.limit;
                state.limit = (state.limit / 2).max(1);
                state.last_throttle = Some(now);
                Some((old_limit, state.limit))
            } else {
                None
            };
            state.success_streak = 0;
            let until = now + cooldown;
            state.cooldown_until = Some(state.cooldown_until.map_or(until, |prev| prev.max(until)));
            (cut, state.limit)
        };
        if let Some((old_limit, limit)) = cut {
            tracing::warn!(
                old_limit,
                new_limit = limit,
                cooldown_ms = cooldown.as_millis() as u64,
                "throttled by object store; backing off concurrency"
            );
        }
        if let Some(rec) = recorder {
            rec.capacity.set(new_limit as u64);
        }
    }

    pub(crate) fn on_success(&self, recorder: Option<&StoreRecorder>) {
        let raised = {
            let mut state = lock(&self.state);
            if state.limit < self.max_capacity {
                state.success_streak += 1;
                if state.success_streak >= state.limit {
                    state.limit += 1;
                    state.success_streak = 0;
                    Some(state.limit)
                } else {
                    None
                }
            } else {
                None
            }
        };
        if let Some(new_limit) = raised {
            self.notify.notify_one();
            if let Some(rec) = recorder {
                rec.capacity.set(new_limit as u64);
            }
        }
    }
}

pub(crate) struct Remote {
    pub(crate) slots: AdaptiveSlots,
    /// That of the process, from the first remote read of this store on.
    pub(crate) shared: OnceLock<Arc<Shared>>,
    /// The clients this store has used, by server and by bucket: one stays the same for the whole run, whatever
    /// becomes of the variables meanwhile.
    pub(crate) servers: Mutex<HashMap<String, Arc<dyn ObjectStore>>>,
    pub(crate) buckets: Mutex<HashMap<String, Arc<AmazonS3>>>,
    pub(crate) bucket_configs: Mutex<HashMap<String, BucketConfig>>,
    pub(crate) patience: Duration,
    pub(crate) first_wait: Duration,
    pub(crate) is_stopped: AtomicBool,
    pub(crate) stop: Notify,
    /// Set when the store is closed, for the requests of `Store::start` that are open then.
    pub(crate) is_closed: AtomicBool,
    pub(crate) closed: Notify,
    /// How many requests of `Store::start` have not ended.
    pub(crate) open: Mutex<usize>,
    pub(crate) none_open: Condvar,
    pub(crate) recorder: Option<Arc<StoreRecorder>>,
}

/// What `work` gives, or `None` once `ended` is over. `ended` is asked first every time, and after it `work` does
/// nothing more: when a store ends, a request that waited for a slot gets the slot of one that ended before it, and
/// from there it would open a connection only to close it.
pub(crate) async fn unless<T>(ended: impl Future<Output = ()>, work: impl Future<Output = T>) -> Option<T> {
    let (mut ended, mut work) = (pin!(ended), pin!(work));
    poll_fn(|context| match ended.as_mut().poll(context) {
        Poll::Ready(()) => Poll::Ready(None),
        Poll::Pending => work.as_mut().poll(context).map(Some),
    })
    .await
}

/// A request of `Store::start` that has not ended: its callback, and its place in the count of its store.
pub(crate) struct Open<F> {
    remote: Arc<Remote>,
    done: Option<F>,
}

impl<F: FnMut(Result<(usize, Loaded)>) + Send> Open<F> {
    pub(crate) fn new(remote: Arc<Remote>, done: F) -> Self {
        *lock(&remote.open) += 1;
        Open { remote, done: Some(done) }
    }

    /// Reads and answers read by read, until the store is closed.
    pub(crate) async fn read(mut self, reads: Vec<ReadRange>, versions: Vec<Option<Arc<str>>>) {
        let remote = self.remote.clone();
        // Registered before looking at `is_closed`, so a close between the two cannot be missed.
        let mut closed = pin!(remote.closed.notified());
        closed.as_mut().enable();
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

impl Remote {
    /// What the process keeps for its stores.
    pub(crate) fn shared(&self) -> Result<&Arc<Shared>> {
        if self.shared.get().is_none() {
            // A second caller may have been faster. It has set the same one.
            let _ = self.shared.set(Shared::of_process()?);
        }
        self.shared.get().ok_or_else(|| Error::internal("no io threads"))
    }

    /// [`Remote::shared`] for a call that waits on this thread for its answer, which a thread of a tokio runtime
    /// must not do.
    pub(crate) fn to_wait(&self) -> Result<&Arc<Shared>> {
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
        if let Some(client) = lock(&self.servers).get(&server).cloned() {
            return Ok((client, key));
        }
        let client = self.shared()?.server(&server)?;
        let client = lock(&self.servers).entry(server).or_insert(client).clone();
        Ok((client, key))
    }

    /// The client of a bucket: uses any explicit [`BucketConfig`] registered on this store, plus any
    /// region discovered from a cross-region S3 redirect.
    pub(crate) fn bucket(&self, name: &str) -> Result<Arc<AmazonS3>> {
        if let Some(client) = lock(&self.buckets).get(name).cloned() {
            return Ok(client);
        }
        let cfg = lock(&self.bucket_configs).get(name).cloned().unwrap_or_default();
        let client = self.shared()?.bucket_with(name, &cfg)?;
        Ok(lock(&self.buckets).entry(name.into()).or_insert(client).clone())
    }

    /// Rebuilds the cached S3 client for `name` targeting a newly discovered `region` (from a `301`/`400`
    /// redirect response) and remembers it on `Shared`. Returns `Ok(None)` if the bucket already had an
    /// explicit or matching region set.
    fn redirect_bucket_region(&self, name: &str, new_region: &str) -> Result<Option<Arc<AmazonS3>>> {
        let mut cfg = lock(&self.bucket_configs).get(name).cloned().unwrap_or_default();
        if cfg.region.as_deref() == Some(new_region) {
            return Ok(None);
        }
        tracing::info!(bucket = name, region = new_region, "detected S3 bucket region from redirect");
        self.shared()?.remember_region(name, new_region.to_string());
        cfg.region = Some(new_region.to_string());
        let client = self.shared()?.bucket_with(name, &cfg)?;
        lock(&self.bucket_configs).insert(name.to_string(), cfg);
        lock(&self.buckets).insert(name.to_string(), client.clone());
        Ok(Some(client))
    }

    /// The objects directly under an `s3://` address, or the one object that it names.
    pub(crate) async fn list(&self, address: &str) -> Result<Vec<Listed>> {
        self.list_inner(address, false).await
    }

    /// All objects recursively under an `s3://` address, or the one object that it names.
    pub(crate) async fn list_recursive(&self, address: &str) -> Result<Vec<Listed>> {
        self.list_inner(address, true).await
    }

    async fn list_inner(&self, address: &str, recursive: bool) -> Result<Vec<Listed>> {
        // Registered before looking at `is_stopped`, so a stop between the two cannot be missed.
        let mut stop = pin!(self.stop.notified());
        stop.as_mut().enable();
        if self.is_stopped.load(SeqCst) {
            return Err(Error::cancelled("stopped"));
        }
        unless(stop, self.listed(address, recursive)).await.unwrap_or_else(|| Err(Error::cancelled("stopped")))
    }

    async fn listed(&self, address: &str, recursive: bool) -> Result<Vec<Listed>> {
        let (bucket, key) = in_bucket(address)?;
        let mut client = self.bucket(bucket)?;
        // Without the delimiter at its end, `data` would also find the objects of `database`.
        let prefix = (!key.as_ref().is_empty()).then(|| format!("{key}/"));
        let (mut found, mut has_folders, mut token) = (vec![], false, None);
        let mut redirected = false;
        loop {
            // A page is one request, so each has its own attempts and its own patience.
            let mut attempts = self.attempts(address).await?;
            let PaginatedListResult { result, page_token } = loop {
                let delimiter = (!recursive).then(|| "/".into());
                let options = PaginatedListOptions { delimiter, page_token: token.clone(), ..Default::default() };
                match self.sent(self.page(&client, prefix.as_deref(), options)).await {
                    Ok(res) => break res,
                    Err(failure) => {
                        if !redirected
                            && let Some(region) = failure.redirect_region.as_deref()
                            && let Some(next) = self.redirect_bucket_region(bucket, region)?
                        {
                            client = next;
                            redirected = true;
                            continue;
                        }
                        attempts.again(failure).await?;
                    }
                }
            };
            has_folders |= !result.common_prefixes.is_empty();
            // A store may hold an empty object under the name of the folder itself.
            let objects = result.objects.into_iter().filter(|object| object.location != key);
            found.extend(objects.map(|object| Listed {
                name: format!("s3://{bucket}/{}", object.location),
                size: object.size,
                version: meta_version(&object),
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
    pub(crate) fn stalled(&self, of_bucket: bool) -> Failure {
        let from = if of_bucket { ", from the bucket or from where its credentials come from" } else { "" };
        Failure::passing(format!("no answer for {:?}{from}", self.patience))
    }

    pub(crate) async fn page(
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
    pub(crate) async fn about(
        &self,
        client: &dyn ObjectStore,
        key: &Key,
    ) -> std::result::Result<Option<(u64, Option<Arc<str>>)>, Failure> {
        let stalled = |_| self.stalled(true);
        let options = GetOptions { head: true, ..GetOptions::default() };
        match timeout(self.patience, client.get_opts(key, options)).await.map_err(stalled)? {
            Ok(answer) => Ok(Some((answer.meta.size, meta_version(&answer.meta)))),
            Err(object_store::Error::NotFound { .. }) => Ok(None),
            Err(error) => Err(Failure::of(&error, true)),
        }
    }

    /// Reads all ranges at the same time, and calls `take` with the place and the bytes of each as soon as it is there.
    /// `versions` as in `Store::start`.
    pub(crate) async fn read(
        &self,
        reads: &[ReadRange],
        versions: &[Option<Arc<str>>],
        take: impl FnMut(usize, Loaded) + Send,
    ) -> Result<()> {
        // Registered before looking at `is_stopped`, so a stop between the two cannot be missed.
        let mut stop = pin!(self.stop.notified());
        stop.as_mut().enable();
        if self.is_stopped.load(SeqCst) {
            return Err(Error::cancelled("stopped"));
        }
        // The requests are steps of one task, so none ever waits for this lock.
        let take = Mutex::new(take);
        for (read, _) in reads.iter().enumerate().filter(|(_, read)| is_empty(read)) {
            (*lock(&take))(read, Loaded { bytes: Bytes::new(), version: versions[read].clone() });
        }
        let requests = join_with_versions(reads, Some(versions));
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
        let (mut client, key) = self.client(&request.object)?;
        let hides = is_s3(&request.object);
        let s3_bucket = hides.then(|| in_bucket(&request.object).ok().map(|(b, _)| b.to_string())).flatten();
        let mut attempts = self.attempts(&request.object).await?;
        let mut arriving = Arriving::new(request, reads);
        let mut version = expected.clone();
        let mut redirected = false;
        loop {
            let range = request.range.as_ref().map(|range| arriving.at..range.end);
            if range.is_none() {
                (arriving, version) = (Arriving::new(request, reads), expected.clone());
            }
            let attempt = self.attempt(&*client, &key, range, hides, &mut version, |piece, answer_end, version| {
                let mut take = lock(take);
                let take = |read, bytes| (*take)(read, Loaded { bytes, version: version.clone() });
                match piece {
                    Some(piece) => arriving.add(piece, answer_end, take),
                    None => arriving.end(take),
                }
            });
            let Err(failure) = self.sent(attempt).await else { return Ok(()) };
            // The connection may fail after the last byte.
            if request.range.is_some() && arriving.open.is_empty() {
                return Ok(());
            }
            if !redirected
                && let (Some(bucket), Some(region)) = (s3_bucket.as_deref(), failure.redirect_region.as_deref())
                && let Some(next) = self.redirect_bucket_region(bucket, region)?
            {
                client = next;
                redirected = true;
                continue;
            }
            attempts.again(failure).await?;
        }
    }

    /// Sends a request for `object` until it is answered. `send` is one attempt.
    pub(crate) async fn answered<T, A>(&self, object: &str, send: impl Fn() -> A) -> Result<T>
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

    /// Makes one attempt, records it, and updates per-store AIMD concurrency on success or `429`/`503`.
    pub(crate) async fn sent<T>(
        &self,
        attempt: impl Future<Output = std::result::Result<T, Failure>>,
    ) -> std::result::Result<T, Failure> {
        let sent = self.recorder.as_deref().map(Sent::new);
        let answer = ASKING.scope(self.recorder.clone(), attempt).await;
        match &answer {
            Ok(_) => self.slots.on_success(self.recorder.as_deref()),
            Err(failure) if failure.is_throttle => {
                self.slots.on_throttle(self.first_wait, self.first_wait, self.recorder.as_deref());
            }
            Err(_) => {}
        }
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
        mut take: impl FnMut(Option<&Bytes>, u64, &Option<Arc<str>>),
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
            let found = crate::client::meta_version(&answer.meta);
            if version.is_some() && found.is_some() && *version != found {
                let message = "the object was replaced while it was read".to_string();
                return Err(Failure::fatal(message));
            }
            if found.is_some() {
                *version = found;
            }
            let answer_end = answer.range.end;
            let size = answer_end - answer.range.start;
            let mut pieces = answer.into_stream();
            let mut came = 0;
            while let Some(piece) = timeout(self.patience, pieces.next()).await.map_err(stalled)? {
                let piece = piece.map_err(|error| Failure::of(&error, hides))?;
                came += piece.len() as u64;
                if let Some(recorder) = &self.recorder {
                    recorder.bytes_read.add(piece.len() as u64);
                }
                take(Some(&piece), answer_end, version);
            }
            if came != size {
                return Err(Failure::passing(format!("the answer has {came} bytes in place of {size}")));
            }
        }
        take(None, 0, version);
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
    _slot: AdaptivePermit<'a>,
}

impl Attempts<'_> {
    /// Waits before the next attempt. The error is that of `failure` if there is to be none.
    async fn again(&mut self, failure: Failure) -> Result<()> {
        let object = self.object;
        self.made += 1;
        if !failure.can_pass {
            return Err(Error::io(format!("{object}: {}", failure.message)));
        }
        let max = failure.max_attempts;
        if self.made >= max {
            return Err(Error::io(format!("{object}: {} ({} attempts)", failure.message, self.made)));
        }
        // Between half of the wait and all of it, so that requests that failed together do not come back together.
        // Every `RandomState` has other keys.
        let random = RandomState::new().hash_one(self.made) as u32 as f64 / u32::MAX as f64;
        let delay = self.wait.mul_f64(0.5 + random / 2.);
        tracing::warn!(
            object,
            attempt = self.made + 1,
            max_attempts = max,
            wait_ms = delay.as_millis() as u64,
            reason = %failure.message,
            "retrying store request"
        );
        sleep(delay).await;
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
pub(crate) struct Failure {
    pub(crate) message: String,
    /// Whether the same request can succeed later.
    pub(crate) can_pass: bool,
    /// Whether the server asked us to slow down (`429` or `503`).
    pub(crate) is_throttle: bool,
    /// Maximum attempts for this class of failure (shorter for credential/IMDS stalls).
    pub(crate) max_attempts: u32,
    /// Target S3 region extracted from a `301 PermanentRedirect` or `400 AuthorizationHeaderMalformed` XML body.
    pub(crate) redirect_region: Option<String>,
}

impl Failure {
    pub(crate) fn fatal(message: String) -> Failure {
        Failure { message, can_pass: false, is_throttle: false, max_attempts: 1, redirect_region: None }
    }

    pub(crate) fn passing(message: String) -> Failure {
        Failure { message, can_pass: true, is_throttle: false, max_attempts: ATTEMPTS, redirect_region: None }
    }

    /// `hides` is for an answer whose body must not be repeated, as that of a bucket.
    pub(crate) fn of(error: &object_store::Error, hides: bool) -> Failure {
        let code = status(error);
        let is_throttle = matches!(code, Some(429 | 503));
        let can_pass = match code {
            // 501: the server does not know the request.
            Some(status) => matches!(status, 408 | 429 | 500 | 502..=599),
            // Without a status, no complete answer came. The other kinds say that the request cannot be sent at all.
            None => cause::<HttpError>(error).is_some_and(|error| error.kind() != HttpErrorKind::InvalidRequest),
        };
        let refused = cause::<RetryError>(error).and_then(|refused| Some((refused.status()?, refused.body())));
        let redirect_region = if hides && matches!(code, Some(301 | 400)) {
            refused.and_then(|(_, body)| body).and_then(extract_redirect_region)
        } else {
            None
        };
        let message = match refused {
            Some((status, body)) if hides => said(&status.to_string(), body.unwrap_or("")),
            _ => error.to_string(),
        };
        let max_attempts = if hides && is_credential_error(&message) { CREDENTIAL_ATTEMPTS } else { ATTEMPTS };
        Failure { message, can_pass, is_throttle, max_attempts, redirect_region }
    }
}

/// Extracts the target AWS region from an S3 `301 PermanentRedirect` or `400 AuthorizationHeaderMalformed` XML body.
pub(crate) fn extract_redirect_region(body: &str) -> Option<String> {
    let xml_tag = |name: &str| {
        let after = body.split_once(&format!("<{name}>"))?.1;
        let value = after.split_once(&format!("</{name}>"))?.0.trim();
        (!value.is_empty()).then(|| value.to_string())
    };
    if let Some(region) = xml_tag("Region") {
        return Some(region);
    }
    if let Some(endpoint) = xml_tag("Endpoint") {
        // Matches `<bucket>.s3.<region>.amazonaws.com` or `<bucket>.s3-<region>.amazonaws.com`.
        if let Some(rest) = endpoint.split_once(".s3.").or_else(|| endpoint.split_once(".s3-")).map(|(_, r)| r)
            && let Some(region) = rest.split('.').next()
            && !region.is_empty()
            && region != "amazonaws"
            && region != "dualstack"
        {
            return Some(region.to_string());
        }
    }
    if let Some((_, rest)) = body.split_once("expecting '")
        && let Some((region, _)) = rest.split_once('\'')
        && !region.is_empty()
    {
        return Some(region.to_string());
    }
    None
}

/// Whether an S3 client error originated while fetching IAM/IMDS/Pod-Identity/STS credentials.
fn is_credential_error(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    lower.contains("credential")
        || lower.contains("imds")
        || lower.contains("169.254.169.254")
        || lower.contains("169.254.170.")
        || lower.contains("webidentity")
}

/// What a bucket answered, without the body: the status and, if the body is the XML of an S3 error, its code and its
/// message.
pub(crate) fn said(status: &str, body: &str) -> String {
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
