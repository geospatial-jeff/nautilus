//! The connections between the processes of a run.
//!
//! The crate listens and dials, protects a connection with TLS and with the handshake of the cluster secret, puts
//! what crosses into frames and keeps it in its order, lets a receiver take in only what it has room for, and
//! notices that a process is gone. It knows nothing of plans, deals or stages: before a run the engine exchanges
//! controls on a [`Connection`], and for the run it hands the connections to [`Links`], through which the runtime
//! sends and receives.
//!
//! What must not be broken here:
//!
//! - **A call that waits is never made on a thread of the net.** [`Net::dial`], [`Listener::accept`],
//!   [`Connection::send`] and [`Connection::receive`] are answered by tasks on the two threads of a [`Net`]. Made
//!   on one of those, such a call would wait for a task that the thread cannot run meanwhile, so it returns an
//!   internal error instead.
//! - **A wait for another process has an end.** Every call that waits takes a patience or has a fixed limit, and a
//!   connection that ends for any reason wakes whoever waits on it.
//! - **A receiver takes a payload off a connection only when it has room for it** (`links`). Until then the bytes
//!   stay with the sender, whose reader has paid for them and waits, and no thread that computes waits anywhere.
//! - **Nothing is sent twice and no connection is made again.** What the end of a connection means for a run is
//!   said in `links`.
//!
//! What this crate cannot see: a process that is alive and does nothing. TCP keepalive, which every connection has,
//! finds a machine that is gone or cannot be reached within 25 seconds while nothing is sent to it. While bytes
//! that were sent to it are not acknowledged, the system gives up only after its own time for resending, which is
//! minutes. That time is not shortened: a receiver whose room is full stops reading on purpose, and the system
//! cannot tell a sender that waits for such a receiver from one whose receiver is gone.

pub mod auth;
mod link;
mod links;
mod tls;
mod wire;

use std::cell::Cell;
use std::io;
use std::net::{IpAddr, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, bounded, unbounded};
use nautilus_core::{Error, Result};
use socket2::{SockRef, TcpKeepalive};
use tokio::net::{TcpListener, TcpStream};
use tokio::runtime::{Builder, Handle, Runtime};
use tokio::task::AbortHandle;
use tokio::time::{sleep, timeout};

pub use link::Connection;
pub use links::{Links, LinksConfig};
pub use wire::{Control, decode_constants, encode_constants};

use link::{Link, Stream};
use tls::Tls;
use wire::Header;

/// Threads that serve the connections of a process. They hardly compute: they copy bytes between the system and
/// the run, and turn a table into a stream and back.
const THREADS: usize = 2;
/// The longest that one attempt to connect may take.
const ATTEMPT: Duration = Duration::from_secs(5);
/// The pause between two attempts.
const PAUSE: Duration = Duration::from_millis(200);
/// TCP keepalive: a connection on which nothing arrived for `IDLE` is probed every `INTERVAL`, and counts as lost
/// after `PROBES` probes without an answer.
const IDLE: Duration = Duration::from_secs(10);
const INTERVAL: Duration = Duration::from_secs(5);
const PROBES: u32 = 3;

thread_local! {
    /// Whether this thread belongs to a `Net`.
    static ON_NET: Cell<bool> = const { Cell::new(false) };
}

pub(crate) fn on_net_thread() -> bool {
    ON_NET.with(Cell::get)
}

/// Refuses a call that waits for the tasks of the net on one of their own threads.
pub(crate) fn not_on_net_thread(call: &str) -> Result<()> {
    match on_net_thread() {
        true => Err(Error::internal(format!("{call} waits, and was called on a thread of the net"))),
        false => Ok(()),
    }
}

/// Locks, also after a panic behind the lock: what the locks of this crate guard is whole between any two
/// statements.
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// When a wait of `patience` is over. `None` if that is later than the clock can say: the wait then has no end.
pub(crate) fn until(patience: Duration) -> Option<Instant> {
    Instant::now().checked_add(patience)
}

/// What is left of a wait that is over at `deadline`. A wait without an end is cut into minutes.
pub(crate) fn remaining(deadline: Option<Instant>) -> Duration {
    deadline.map_or(Duration::from_secs(60), |deadline| deadline.saturating_duration_since(Instant::now()))
}

/// How connections are protected. Both parts are optional; whoever listens beyond the local machine must have a
/// secret, which the caller of [`Net::listen`] checks with [`must_have_secret`].
#[derive(Clone, Default)]
pub struct Security {
    /// The cluster secret, at least 16 bytes. `None`: no handshake is made or expected.
    pub secret: Option<Vec<u8>>,
    /// Certificate, key and CA files in PEM. `None`: no TLS.
    pub tls: Option<TlsFiles>,
}

/// The files of a process that uses TLS. Every process of a cluster needs a certificate that the same CA has
/// signed; they may all use the same one.
#[derive(Clone, Debug)]
pub struct TlsFiles {
    /// The certificate that this process presents, followed by those that lead from it to the CA, if any.
    pub cert: PathBuf,
    /// The private key of the certificate.
    pub key: PathBuf,
    /// The certificate of the CA. A process is accepted if its certificate is signed by it.
    pub ca: PathBuf,
}

/// Refuses to listen on `host` without a secret, unless `host` is the local machine ([`is_loopback`]). A process in
/// a container has to listen on all interfaces, so the address it listens on cannot keep others out; the secret
/// does. The error has the kind `Invalid` and the text of the Python engine on the branch `main`.
pub fn must_have_secret(host: &str, security: &Security) -> Result<()> {
    if security.secret.is_some() || is_loopback(host) {
        return Ok(());
    }
    Err(Error::invalid(format!(
        "refusing to bind '{host}' (a non-loopback interface) without a cluster secret: set NAUTILUS_CLUSTER_SECRET \
         (the same value on every node) — e.g. `export NAUTILUS_CLUSTER_SECRET=$(openssl rand -hex 32)` — or bind \
         127.0.0.1 for a local-only run"
    )))
}

/// Whether `host` names only this machine: a loopback address, or a name whose every address is one. `""`,
/// `0.0.0.0` and `::` are not, because they stand for all interfaces; neither is a name that cannot be resolved.
pub fn is_loopback(host: &str) -> bool {
    if matches!(host, "" | "0.0.0.0" | "::") {
        return false;
    }
    if let Ok(address) = host.parse::<IpAddr>() {
        return address.is_loopback();
    }
    let Ok(addresses) = (host, 0).to_socket_addrs() else { return false };
    let addresses: Vec<_> = addresses.collect();
    !addresses.is_empty() && addresses.iter().all(|address| address.ip().is_loopback())
}

/// The threads that serve the connections of one process, and how the connections are protected. Dropping it
/// closes everything that was made from it: listeners, connections, and the connections of a [`Links`].
pub struct Net {
    /// For the tasks. It stays usable after `runtime` is gone, and then starts nothing.
    handle: Handle,
    /// Taken out when the `Net` is dropped.
    runtime: Option<Runtime>,
    tls: Option<Arc<Tls>>,
    secret: Option<Arc<Vec<u8>>>,
}

impl Net {
    /// Starts the threads and reads the TLS files, if there are any. An error of kind `Invalid` for a secret of
    /// fewer than 16 bytes and for TLS files that cannot be read or do not fit together.
    pub fn new(security: Security) -> Result<Net> {
        if let Some(secret) = security.secret.as_ref().filter(|secret| secret.len() < auth::SHORTEST_SECRET) {
            return Err(Error::invalid(format!(
                "cluster secret is {} bytes; use at least {} (e.g. `openssl rand -hex 32`)",
                secret.len(),
                auth::SHORTEST_SECRET
            )));
        }
        let tls = security.tls.as_ref().map(Tls::load).transpose()?;
        let runtime = Builder::new_multi_thread()
            .worker_threads(THREADS)
            .thread_name("nautilus-net")
            .enable_all()
            .on_thread_start(|| ON_NET.with(|on_net| on_net.set(true)))
            .build()
            .map_err(|error| Error::io(format!("the threads of the net cannot start: {error}")))?;
        Ok(Net {
            handle: runtime.handle().clone(),
            runtime: Some(runtime),
            tls: tls.map(Arc::new),
            secret: security.secret.map(Arc::new),
        })
    }

    /// Listens on `host`, where `""` stands for all interfaces, and on `port`, where 0 stands for any that is free.
    /// Connections are accepted from now on, also while nobody calls [`Listener::accept`]. An error of kind `Io` if
    /// the address cannot be listened on.
    pub fn listen(&self, host: &str, port: u16) -> Result<Listener> {
        let wrong = |error: io::Error| Error::io(format!("cannot listen on {host}:{port}: {error}"));
        let all = if host.is_empty() { "0.0.0.0" } else { host };
        let listener = std::net::TcpListener::bind((all, port)).map_err(wrong)?;
        listener.set_nonblocking(true).map_err(wrong)?;
        let port = listener.local_addr().map_err(wrong)?.port();
        let listener = {
            // The listener registers with the threads of the net, which it finds through this.
            let _net = self.handle.enter();
            TcpListener::from_std(listener).map_err(wrong)?
        };
        let (accepted, arrivals) = unbounded();
        let rejected = Arc::new(AtomicU64::new(0));
        let (tls, secret) = (self.tls.clone(), self.secret.clone());
        let welcome = Welcome { tls, secret, accepted, rejected: rejected.clone() };
        let task = self.handle.spawn(accept_all(listener, welcome)).abort_handle();
        Ok(Listener { port, arrivals, rejected, task })
    }

    /// Connects to a listener, and tries again until `patience` is over: one attempt takes at most 5 seconds, and
    /// 0.2 seconds pass between two. Then come TLS, if this `Net` has it, and the handshake, if it has a secret;
    /// neither is tried again.
    ///
    /// Errors: kind `Io` with `daemon at {host}:{port} never accepted within {patience}s` and the last cause if no
    /// attempt connected, and for a failure of TLS; kind `Invalid` for a failed handshake, with `{host}:{port}: ` and
    /// then the texts of the Python engine on the branch `main`.
    pub fn dial(&self, host: &str, port: u16, patience: Duration) -> Result<Connection> {
        not_on_net_thread("Net::dial")?;
        let (done, wait) = bounded(1);
        let dialing = dial(host.to_string(), port, patience, self.tls.clone(), self.secret.clone());
        self.handle.spawn(async move {
            let _ = done.send(dialing.await);
        });
        // The task answers or is dropped, which closes the channel.
        wait.recv().unwrap_or_else(|_| Err(Error::internal("the threads of the net have ended")))
    }
}

impl Drop for Net {
    fn drop(&mut self) {
        let Some(runtime) = self.runtime.take() else { return };
        // Tasks are dropped where they wait, which ends their connections.
        match on_net_thread() {
            // A thread cannot wait for its own end.
            true => runtime.shutdown_background(),
            // A lookup of a name that is under way on a thread of its own is not waited for longer than this.
            false => runtime.shutdown_timeout(Duration::from_secs(1)),
        }
    }
}

/// Keepalive, so that a machine that is gone is noticed on a connection on which nothing is sent, and no delay of
/// small writes: a frame is written whole and then waited for.
fn tune(tcp: &TcpStream) -> io::Result<()> {
    tcp.set_nodelay(true)?;
    let keepalive = TcpKeepalive::new().with_time(IDLE).with_interval(INTERVAL).with_retries(PROBES);
    SockRef::from(tcp).set_tcp_keepalive(&keepalive)
}

async fn connect(host: &str, port: u16, patience: Duration) -> Result<TcpStream> {
    let start = Instant::now();
    let mut cause: Option<String> = None;
    loop {
        let left = patience.saturating_sub(start.elapsed());
        if left.is_zero() {
            let never = format!("daemon at {host}:{port} never accepted within {:.0}s", patience.as_secs_f64());
            return Err(Error::io(match cause {
                Some(cause) => format!("{never}: {cause}"),
                None => never,
            }));
        }
        match timeout(left.min(ATTEMPT), TcpStream::connect((host, port))).await {
            Ok(Ok(tcp)) => return Ok(tcp),
            Ok(Err(error)) => cause = Some(error.to_string()),
            Err(_) => cause = Some("the attempt to connect got no answer".to_string()),
        }
        sleep(PAUSE.min(patience.saturating_sub(start.elapsed()))).await;
    }
}

async fn dial(
    host: String,
    port: u16,
    patience: Duration,
    tls: Option<Arc<Tls>>,
    secret: Option<Arc<Vec<u8>>>,
) -> Result<Connection> {
    let tcp = connect(&host, port, patience).await?;
    let peer = format!("{host}:{port}");
    tune(&tcp).map_err(|error| Error::io(format!("{peer}: {error}")))?;
    let mut stream: Stream = match &tls {
        Some(tls) => match timeout(auth::LIMIT, tls.connect(&host, tcp)).await {
            Ok(Ok(stream)) => Box::new(stream),
            Ok(Err(error)) => return Err(Error::io(format!("TLS with {peer}: {error}"))),
            Err(_) => return Err(Error::io(format!("TLS with {peer}: no answer within {:?}", auth::LIMIT))),
        },
        None => Box::new(tcp),
    };
    if let Some(secret) = &secret {
        auth::client(&mut stream, secret).await.map_err(|error| error.at(&peer))?;
    }
    let (reader, writer) = link::split(stream);
    Ok(Connection::new(Link::start(reader, writer, peer, None)))
}

/// What a listener needs for each connection.
#[derive(Clone)]
struct Welcome {
    tls: Option<Arc<Tls>>,
    secret: Option<Arc<Vec<u8>>>,
    accepted: Sender<Connection>,
    rejected: Arc<AtomicU64>,
}

async fn accept_all(listener: TcpListener, welcome: Welcome) {
    loop {
        match listener.accept().await {
            Ok((tcp, address)) => {
                tokio::spawn(greet(tcp, address.to_string(), welcome.clone()));
            }
            // The process has no file descriptor left, or the other side gave up before it was accepted. Neither
            // ends the listener; the pause keeps the first from turning into a loop that never waits.
            Err(_) => sleep(Duration::from_millis(50)).await,
        }
    }
}

/// Brings one accepted connection to its first frame, each on a task of its own, so that a peer that takes its
/// time holds up nobody else.
async fn greet(tcp: TcpStream, peer: String, welcome: Welcome) {
    let Welcome { tls, secret, accepted, rejected } = welcome;
    let first_frame = async move {
        tune(&tcp)?;
        let mut stream: Stream = match &tls {
            Some(tls) => Box::new(tls.accept(tcp).await?),
            None => Box::new(tcp),
        };
        if let Some(secret) = &secret {
            auth::server(&mut stream, secret).await?;
        }
        let (mut reader, writer) = link::split(stream);
        // Without TLS and a secret nothing else tells a process of a run from whoever only looks whether the port
        // is open. With them it is still the first moment at which the connection is of use.
        let first =
            wire::read_header(&mut reader).await?.ok_or_else(|| Error::lost("closed before its first frame"))?;
        Ok::<_, Error>((reader, writer, Header::decode(&first)?))
    };
    match timeout(auth::LISTENER_LIMIT, first_frame).await {
        Ok(Ok((reader, writer, first))) => {
            // If the listener is gone, the connection is dropped here, which closes it.
            let _ = accepted.send(Connection::new(Link::start(reader, writer, peer, Some(first))));
        }
        _ => {
            rejected.fetch_add(1, SeqCst);
        }
    }
}

/// Accepts the connections of other processes. Dropping it stops the listening; connections that it has returned
/// stay.
pub struct Listener {
    port: u16,
    arrivals: Receiver<Connection>,
    rejected: Arc<AtomicU64>,
    task: AbortHandle,
}

impl Listener {
    /// The port it listens on.
    pub fn port(&self) -> u16 {
        self.port
    }

    /// The next connection that is ready, or `None` if none is within `patience`. A connection is ready when it is
    /// through TLS and the handshake, as far as this `Net` has them, and the header of its first frame has arrived:
    /// the side that dials has to speak first. A peer that does not get there within 12 seconds, because it
    /// connects and closes, sends something else, fails the handshake or says nothing, is dropped and counted
    /// ([`rejected`](Listener::rejected)) and never returned: a health probe is such a peer.
    pub fn accept(&self, patience: Duration) -> Result<Option<Connection>> {
        not_on_net_thread("Listener::accept")?;
        match self.arrivals.recv_timeout(patience) {
            Ok(connection) => Ok(Some(connection)),
            Err(RecvTimeoutError::Timeout) => Ok(None),
            Err(RecvTimeoutError::Disconnected) => Err(Error::internal("the threads of the net have ended")),
        }
    }

    /// How many peers were dropped because they did not become ready, see [`accept`](Listener::accept).
    pub fn rejected(&self) -> u64 {
        self.rejected.load(SeqCst)
    }
}

impl Drop for Listener {
    fn drop(&mut self) {
        self.task.abort();
    }
}
