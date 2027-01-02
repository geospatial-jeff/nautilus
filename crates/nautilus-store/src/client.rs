//! Process-wide I/O runtime, HTTP/S3 client pool, and address parsing.

use std::collections::HashMap;
use std::ffi::OsString;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use nautilus_core::{Error, Result, lock};
use object_store::aws::{AmazonS3, AmazonS3Builder};
use object_store::http::HttpBuilder;
use object_store::path::Path as Key;
use object_store::{ClientOptions, ObjectStore, RetryConfig};
use tokio::runtime::Runtime;

use crate::dns::Names;

const IO_THREADS: usize = 2;
/// The most threads on which the io runtime runs what blocks. Only a bucket whose credentials are a token in a file
/// uses one, to read that file.
const BLOCKING_THREADS: usize = 4;

/// How long opening a connection may take. A request that needs the connection has failed then, and is sent again.
const CONNECT: Duration = Duration::from_secs(5);

/// Per-read idle timeout on the underlying HTTP client. Bounds stalled credential/IMDS/STS fetches without
/// limiting large streaming S3 object reads (the timer resets after every received chunk).
const READ_TIMEOUT: Duration = Duration::from_secs(10);

/// Total retry budget for internal credential fetches (IMDSv2 / EKS Pod Identity / STS).
const CREDENTIAL_RETRY_TIMEOUT: Duration = Duration::from_secs(10);

/// How long a connection that no request uses is kept. Amazon S3 closes one after 25 to 30 seconds (measured from
/// us-east-2 on 2026-12-31), and a request that is sent at that moment fails and is sent again. So this process
/// closes the connection first.
const IDLE: Duration = Duration::from_secs(20);

/// The most clients of servers or of buckets that a process keeps while no store uses them.
pub(crate) const CLIENTS: usize = 64;

/// Explicit per-bucket S3 client settings (e.g. from VirtualiZarr `ManifestStore` registries,
/// Icechunk `virtual_chunk_containers`, or explicit user `storage_options`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct BucketConfig {
    /// Explicit AWS region for this bucket (overrides `AWS_REGION` / `AWS_DEFAULT_REGION`).
    pub region: Option<String>,
    /// When `true`, sends unsigned requests (`skip_signature`) for public S3 buckets.
    pub anonymous: bool,
    /// Optional custom S3 endpoint URL (e.g. MinIO, R2, or custom S3-compatible service).
    pub endpoint: Option<String>,
}

/// What a process keeps for all its stores, as long as it lives. `DESIGN.md`, "Reading from a distant store", has
/// why.
///
/// A client never outlives `io`: the connections of a client are tasks of the runtime on which they were opened, and
/// they end with it.
pub(crate) struct Shared {
    /// The process that made this. A child that `fork` made has it too, and none of its threads.
    process: u32,
    /// `None` only while this is dropped.
    io: Option<Runtime>,
    names: Names,
    /// One per HTTP server and [`environment`].
    servers: Mutex<HashMap<(String, u64), Arc<dyn ObjectStore>>>,
    /// One per `(bucket, config, environment)`.
    buckets: Mutex<HashMap<(String, BucketConfig, u64), Arc<AmazonS3>>>,
    /// Discovered S3 regions for buckets that returned a cross-region redirect, keyed by `(bucket, environment)`.
    regions: Mutex<HashMap<(String, u64), String>>,
}

static SHARED: Mutex<Option<Arc<Shared>>> = Mutex::new(None);

impl Shared {
    /// That of this process, made at the first call.
    pub(crate) fn of_process() -> Result<Arc<Shared>> {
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

    pub(crate) fn new(names: Names) -> Result<Shared> {
        let io = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(IO_THREADS)
            .max_blocking_threads(BLOCKING_THREADS)
            .thread_name("nautilus-io")
            .enable_all()
            .build()?;
        let (servers, buckets, regions) = (Mutex::default(), Mutex::default(), Mutex::default());
        Ok(Shared { process: std::process::id(), io: Some(io), names, servers, buckets, regions })
    }

    pub(crate) fn io(&self) -> Result<&Runtime> {
        self.io.as_ref().ok_or_else(|| Error::internal("no io threads"))
    }

    /// The client of an HTTP server, as `scheme://host`.
    pub(crate) fn server(&self, server: &str) -> Result<Arc<dyn ObjectStore>> {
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

    /// The client of a bucket, made from the `AWS_` variables as they are now plus any explicit [`BucketConfig`].
    pub(crate) fn bucket_with(&self, name: &str, config: &BucketConfig) -> Result<Arc<AmazonS3>> {
        let env = environment();
        let mut effective = config.clone();
        if effective.region.is_none()
            && let Some(discovered) = lock(&self.regions).get(&(name.to_string(), env)).cloned()
        {
            effective.region = Some(discovered);
        }
        let mut buckets = lock(&self.buckets);
        let key = (name.to_string(), effective.clone(), env);
        if let Some(client) = buckets.get(&key) {
            return Ok(client.clone());
        }
        // After `from_env`, so that these hold whatever the variables say of the client: a bucket is asked as a server
        // is, and whether it is reached over HTTP is what the endpoint says.
        let mut builder = AmazonS3Builder::from_env()
            .with_bucket_name(name)
            .with_client_options(options(&self.names))
            .with_retry(once());
        if let Some(region) = &effective.region {
            builder = builder.with_region(region);
        }
        if effective.anonymous {
            builder = builder.with_skip_signature(true);
        }
        if let Some(endpoint) = &effective.endpoint {
            builder = builder.with_endpoint(endpoint);
        }
        let client = Arc::new(builder.build().map_err(|e| Error::invalid(format!("s3://{name}: {e}")))?);
        make_room(&mut buckets);
        buckets.insert(key, client.clone());
        Ok(client)
    }

    /// Remembers a region discovered from an S3 cross-region redirect (`301 PermanentRedirect` /
    /// `400 AuthorizationHeaderMalformed`) so subsequent requests hit the bucket's real region directly.
    pub(crate) fn remember_region(&self, bucket: &str, region: String) {
        lock(&self.regions).insert((bucket.to_string(), environment()), region);
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        // Not by dropping the runtime, which waits for its threads and so cannot be done on one of them. That of the
        // process is never dropped; this is for the ones that tests make.
        if let Some(io) = self.io.take() {
            io.shutdown_background();
        }
    }
}

/// Before a client is kept: if [`CLIENTS`] are kept already, those go that no store and no request holds. Their
/// connections are closed with them.
pub(crate) fn make_room<K, C: ?Sized>(clients: &mut HashMap<K, Arc<C>>) {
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
pub(crate) fn digest(variables: impl Iterator<Item = (OsString, OsString)>) -> u64 {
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

/// The version that an `ETag` names. A listing and a read put it in quotes, and not every store does so in both.
pub(crate) fn version(tag: Option<&str>) -> Option<Arc<str>> {
    tag.map(|tag| tag.trim_matches('"').into())
}

/// The version fingerprint of a remote object: `ETag` if present, otherwise a fallback from `Last-Modified` and
/// `Content-Length` so unversioned HTTP objects modified between planning and reading are still detected.
pub(crate) fn meta_version(meta: &object_store::ObjectMeta) -> Option<Arc<str>> {
    if let Some(tag) = version(meta.e_tag.as_deref()) {
        return Some(tag);
    }
    let ts = meta.last_modified.timestamp();
    if ts != 0 {
        return Some(format!("lm:{ts}:{}", meta.size).into());
    }
    if meta.size > 0 {
        return Some(format!("sz:{}", meta.size).into());
    }
    None
}

pub(crate) fn is_s3(object: &str) -> bool {
    object.starts_with("s3://")
}

/// The bucket of an `s3://` address and the name in it, which is empty for the bucket itself.
pub(crate) fn in_bucket(address: &str) -> Result<(&str, Key)> {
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
        // `read_timeout` resets on each chunk read, bounding stalled credential/IMDS/STS fetches without cutting streams.
        .with_timeout_disabled()
        .with_connect_timeout(CONNECT)
        .with_read_timeout(READ_TIMEOUT)
        // One connection for each open request: `DESIGN.md`, "Reading from a distant store".
        .with_http1_only()
        .with_pool_idle_timeout(IDLE)
        .with_dns_resolver(Arc::new(names.clone()))
}

/// `Attempts` sends a request again, so the client does not. Bounds internal credential retries as well.
fn once() -> RetryConfig {
    RetryConfig { max_retries: 0, retry_timeout: CREDENTIAL_RETRY_TIMEOUT, ..RetryConfig::default() }
}
