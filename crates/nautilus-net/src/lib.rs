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
//! A process that is gone, and could close nothing, is noticed by every process that waits for bytes from it: `link`
//! has how and after what time, and `DESIGN.md`, "A run on several processes", has why and at what price.
//!
//! That time counts only while a side waits for bytes. A receiver whose room is full stops reading on purpose and
//! waits for room, and its sender may then be unable to write; a process that is lost meanwhile is noticed when the
//! receiver reads again. For the same reason the system's time for resending is not shortened: the system cannot
//! tell a sender that waits for such a receiver from one whose receiver is gone.
//!
//! What this crate cannot see: a process whose threads of the net run while the rest of it does nothing. It goes
//! on writing frames.

mod auth;
mod link;
mod links;
mod tls;
mod wire;

use std::cell::Cell;
use std::hash::{BuildHasher, RandomState};
use std::io;
use std::net::{IpAddr, SocketAddr, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, bounded, unbounded};
use nautilus_core::{Error, Result};
use socket2::{SockRef, TcpKeepalive};
use tokio::net::{TcpListener, TcpStream};
use tokio::runtime::{Builder, Handle, Runtime};
use tokio::sync::mpsc::{UnboundedSender, unbounded_channel};
use tokio::task::AbortHandle;
use tokio::time::{sleep, timeout};

pub use link::{Connection, ControlSender};
pub use links::{Links, LinksConfig, Written};
pub use wire::{Control, decode_constants, encode_constants};

use link::{Link, Stream, Times};
use tls::Tls;
use wire::Header;

/// Threads that serve the connections of a process. They copy bytes between the system and the run, turn a table
/// into a stream and back, and with TLS encrypt and decrypt every byte.
const THREADS: usize = 2;
/// The longest that the connects of one attempt may take together. Each address of the name has an equal share,
/// so that one that does not answer leaves the others their time.
const ATTEMPT: Duration = Duration::from_secs(5);
/// The shortest pause between two attempts.
const PAUSE: Duration = Duration::from_millis(100);
/// Where the pause stops growing. A name that has no address yet is answered at once, so without a longer pause every
/// process that dials would ask the name server several times a second until its patience is over.
const LONGEST_PAUSE: Duration = Duration::from_secs(1);
/// How much longer a pause may be. Every pause has another length, so that processes which dial one daemon at the
/// same moment, as the daemons of a run do, do not come back to it at the same moment.
const SPREAD: Duration = Duration::from_millis(200);
/// How long a lookup of a name may be without an answer before a second lookup of the same name is started beside
/// it. A lookup whose question or answer was lost on the way waits 5 seconds in the system's resolver before it
/// asks again, which was measured; a second lookup asks at once.
const SECOND_LOOKUP: Duration = Duration::from_secs(1);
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

pub(crate) use nautilus_core::lock;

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
/// does. The error has the kind `Invalid`.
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
    /// The idle time and the silence of the connections that are made from this `Net`: those of `link`, unless a
    /// test gave it others.
    times: Times,
}

impl Net {
    /// Starts the threads and reads the TLS files, if there are any. The files are read here and never again: every
    /// connection of this `Net` presents and trusts what they held at this moment, so a process that keeps its
    /// `Net`, as a daemon does, takes up a renewed certificate or CA only when it is started again. An error of
    /// kind `Invalid` for a secret of fewer than 16 bytes and for TLS files that cannot be read or do not fit
    /// together.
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
            times: Times { idle: link::IDLE_TIME, silence: link::SILENCE },
        })
    }

    /// For the tests of this crate, which cannot wait as long as a run can: the same `Net`, whose connections
    /// write a frame after `idle` without one and end after `silence` without a byte, in place of the two times of
    /// `link`. To be called before anything is made from the `Net`.
    #[doc(hidden)]
    pub fn with_times(mut self, idle: Duration, silence: Duration) -> Net {
        self.times = Times { idle, silence };
        self
    }

    /// Listens on `host` and on `port`, where 0 stands for any port that is free. An empty `host` stands for
    /// `0.0.0.0`: every IPv4 address of this machine, and no IPv6 address. How many connections may wait to be
    /// accepted, and whether the address can be bound again at once, is what the standard library chooses for a
    /// listening socket: this crate sets neither. Connections are accepted from now on, also while nobody calls
    /// [`Listener::accept`]. An error of kind `Io` if the address cannot be listened on.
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
        let welcome = Welcome { tls, secret, times: self.times, accepted, rejected: rejected.clone() };
        let task = self.handle.spawn(accept_all(listener, welcome)).abort_handle();
        Ok(Listener { port, arrivals, rejected, task })
    }

    /// Connects to a listener, and tries again until `patience` is over. An attempt looks `host` up, unless it is
    /// an address, and connects to the addresses it has one after the other, within 5 seconds for all of them.
    /// The pause between two attempts grows from a tenth of a second to about one, and the next attempt looks the
    /// name up again, so that a daemon which came back under another address is found. Then come TLS, if this `Net` has it, and the handshake, if it has
    /// a secret, each within 10 seconds; neither is tried again. So the call returns within `patience` and 20
    /// seconds.
    ///
    /// Errors: kind `Io` with `daemon at {host}:{port} never accepted within {patience}s` and the cause of the last
    /// attempt, which names the lookup or the connect that failed, if no attempt connected, and for a failure of
    /// TLS; kind `Invalid` for a failed handshake, with `{host}:{port}: ` and then the cause.
    pub fn dial(&self, host: &str, port: u16, patience: Duration) -> Result<Connection> {
        not_on_net_thread("Net::dial")?;
        let (done, wait) = bounded(1);
        let dialing = dial(host.to_string(), port, patience, self.tls.clone(), self.secret.clone(), self.times);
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
            // The two threads end when they have dropped their tasks. One that is in a step which does not wait,
            // such as a call into the run, is not waited for longer than this. No lookup of a name is waited for:
            // it has a thread of its own.
            false => runtime.shutdown_timeout(Duration::from_secs(1)),
        }
    }
}

/// Keepalive, the system's own check for a machine that is gone, and no delay of small writes: the task that
/// writes gathers the small parts of a frame itself (`link`), and what it hands to the system is to leave at once.
fn tune(tcp: &TcpStream) -> io::Result<()> {
    tcp.set_nodelay(true)?;
    let keepalive = TcpKeepalive::new().with_time(IDLE).with_interval(INTERVAL).with_retries(PROBES);
    SockRef::from(tcp).set_tcp_keepalive(&keepalive)
}

/// What a lookup answers: the addresses of the name, or why there are none.
type Found = std::result::Result<Vec<SocketAddr>, String>;

/// Starts a lookup of `host` on a thread of its own, which sends `answer` what the system's resolver says.
///
/// The resolver cannot be interrupted. On a thread of its own it holds up nothing that waits for the threads of
/// the net, which is an attempt to connect and the drop of the `Net`: a thread whose answer nobody takes any more
/// ends when the resolver returns.
fn resolve(host: &str, port: u16, answer: UnboundedSender<Found>) -> std::result::Result<(), String> {
    let name = host.to_string();
    let ask = move || {
        let found = match (name.as_str(), port).to_socket_addrs().map(|addresses| addresses.collect::<Vec<_>>()) {
            Ok(addresses) if addresses.is_empty() => Err(format!("the name {name} has no address")),
            Ok(addresses) => Ok(addresses),
            Err(error) => Err(format!("the lookup of the name {name} failed: {error}")),
        };
        // Nobody listens once the other lookup has answered or the dial is over.
        let _ = answer.send(found);
    };
    let started = std::thread::Builder::new().name("nautilus-lookup".into()).spawn(ask);
    started.map(drop).map_err(|error| format!("the lookup of the name {host} could not start: {error}"))
}

/// The addresses of `host`, each with `port`: `host` itself if it is an address, and otherwise what a lookup of
/// the name answers within `patience`. When the first lookup has not answered after [`SECOND_LOOKUP`], a second
/// is started, and the first answer of the two counts. The error says why there is no address.
async fn look_up(host: &str, port: u16, patience: Duration) -> Found {
    if let Ok(address) = host.parse::<IpAddr>() {
        return Ok(vec![SocketAddr::new(address, port)]);
    }
    let start = Instant::now();
    let unanswered = || format!("the lookup of the name {host} got no answer within {patience:.1?}");
    let (answer, mut answers) = unbounded_channel();
    resolve(host, port, answer.clone())?;
    let found = match timeout(patience.min(SECOND_LOOKUP), answers.recv()).await {
        Ok(found) => found,
        Err(_) => {
            let left = patience.saturating_sub(start.elapsed());
            if left.is_zero() {
                return Err(unanswered());
            }
            // If the second cannot start, the first may still answer.
            let _ = resolve(host, port, answer);
            timeout(left, answers.recv()).await.map_err(|_| unanswered())?
        }
    };
    // No answer and nobody left to give one: a lookup thread has panicked.
    found.unwrap_or_else(|| Err(format!("the lookup of the name {host} ended without an answer")))
}

/// The pause after so many failed attempts: [`PAUSE`], doubled for each up to [`LONGEST_PAUSE`], and a part of
/// [`SPREAD`] that is another one each time.
fn pause(failed: u32) -> Duration {
    // Every `RandomState` has other keys, so what it makes of the same value differs from call to call.
    let part = RandomState::new().hash_one(0u8) % (SPREAD.as_millis() as u64 + 1);
    // Four doublings pass the longest pause, so the shift stays far from its limit.
    (PAUSE * (1 << (failed - 1).min(4))).min(LONGEST_PAUSE) + Duration::from_millis(part)
}

/// Connects to `host` and `port` in one attempt after the other, until one connects or `patience` is over.
async fn connect(host: &str, port: u16, patience: Duration) -> Result<TcpStream> {
    let start = Instant::now();
    let left = || patience.saturating_sub(start.elapsed());
    // Why the last attempt failed: in its lookup, or in its last connect.
    let mut cause: Option<String> = None;
    let mut failed = 0;
    loop {
        if left().is_zero() {
            let never = format!("daemon at {host}:{port} never accepted within {:.0}s", patience.as_secs_f64());
            return Err(Error::io(match cause {
                Some(cause) => format!("{never}: {cause}"),
                None => never,
            }));
        }
        // Again in every attempt: a daemon that was started again may have another address. The lookup has all
        // that is left of the patience: one that is given up goes on on its thread, and a new one would only ask
        // the same again.
        match look_up(host, port, left()).await {
            Ok(addresses) => {
                let (attempt, most) = (Instant::now(), left().min(ATTEMPT));
                for (tried, address) in addresses.iter().enumerate() {
                    // What is left of the attempt, in equal parts for the addresses that are left.
                    let share = most.saturating_sub(attempt.elapsed()) / (addresses.len() - tried) as u32;
                    match timeout(share, TcpStream::connect(*address)).await {
                        Ok(Ok(tcp)) => return Ok(tcp),
                        Ok(Err(error)) => cause = Some(format!("the connect to {address} failed: {error}")),
                        Err(_) => cause = Some(format!("the connect to {address} got no answer within {share:.1?}")),
                    }
                }
            }
            Err(why) => cause = Some(why),
        }
        failed += 1;
        sleep(pause(failed).min(left())).await;
    }
}

async fn dial(
    host: String,
    port: u16,
    patience: Duration,
    tls: Option<Arc<Tls>>,
    secret: Option<Arc<Vec<u8>>>,
    times: Times,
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
    let (reader, writer) = link::split(stream, times.silence);
    Ok(Connection::new(Link::start(reader, writer, peer, None, times.idle)))
}

/// What a listener needs for each connection.
#[derive(Clone)]
struct Welcome {
    tls: Option<Arc<Tls>>,
    secret: Option<Arc<Vec<u8>>>,
    times: Times,
    accepted: Sender<Connection>,
    rejected: Arc<AtomicU64>,
}

/// Maximum concurrent unauthenticated handshakes accepted per listener.
const MAX_CONCURRENT_GREETS: usize = 128;

async fn accept_all(listener: TcpListener, welcome: Welcome) {
    let slots = Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_GREETS));
    loop {
        match listener.accept().await {
            Ok((tcp, address)) => match slots.clone().try_acquire_owned() {
                Ok(permit) => {
                    let welcome = welcome.clone();
                    tokio::spawn(async move {
                        let _permit = permit;
                        greet(tcp, address.to_string(), welcome).await;
                    });
                }
                Err(_) => {
                    welcome.rejected.fetch_add(1, SeqCst);
                }
            },
            // The process has no file descriptor left, or the other side gave up before it was accepted. Neither
            // ends the listener; the pause keeps the first from turning into a loop that never waits.
            Err(_) => sleep(Duration::from_millis(50)).await,
        }
    }
}

/// Brings one accepted connection to its first frame, each on a task of its own, so that a peer that takes its
/// time holds up nobody else.
async fn greet(tcp: TcpStream, peer: String, welcome: Welcome) {
    let Welcome { tls, secret, times, accepted, rejected } = welcome;
    let first_frame = async move {
        tune(&tcp)?;
        let mut stream: Stream = match &tls {
            Some(tls) => Box::new(tls.accept(tcp).await?),
            None => Box::new(tcp),
        };
        if let Some(secret) = &secret {
            auth::server(&mut stream, secret).await?;
        }
        let (mut reader, writer) = link::split(stream, times.silence);
        // Without TLS and a secret nothing else tells a process of a run from whoever only looks whether the port
        // is open. With them it is still the first moment at which the connection is of use.
        let first =
            wire::read_header(&mut reader).await?.ok_or_else(|| Error::lost("closed before its first frame"))?;
        Ok::<_, Error>((reader, writer, Header::decode(&first)?))
    };
    match timeout(auth::LISTENER_LIMIT, first_frame).await {
        Ok(Ok((reader, writer, first))) => {
            // If the listener is gone, the connection is dropped here, which closes it.
            let _ = accepted.send(Connection::new(Link::start(reader, writer, peer, Some(first), times.idle)));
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
    /// ([`rejected`](Listener::rejected)) and never returned: a health probe is such a peer. A process that dialed
    /// with [`Net::dial`] and sends nothing for 5 seconds writes a frame of the kind `Idle`, which is a first frame
    /// too, so a connection that is returned may have no control to receive yet.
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
