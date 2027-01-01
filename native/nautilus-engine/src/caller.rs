//! The calling process's side of a run on several processes: [`run_on`] and [`explain_on`].
//!
//! The calling process dials the daemons, sends each its job, divides the run, and tells all how. It plans its own part
//! while they plan theirs. When each has answered that it is ready, it tells all to go and runs its part like a run on
//! one process, with the daemons as the other processes of its graph. `protocol` has the messages in their order.
//!
//! What must not be broken here:
//!
//! - **The calling thread waits for nothing longer than [`LOOK`] without a look at `cancel`.** So it sends with
//!   `Connection::post`, which does not wait, and leaves the dials to threads. A daemon that does not answer never holds
//!   up the user's Ctrl-C.
//! - **A daemon that has a job is always told how the job ends.** Before the run, giving up means dropping the
//!   connections, and a daemon whose caller is gone ends its job. Once [`Links`] has the connections, a failure is
//!   told on them: by the runtime if the run has begun, by this module if it has not.
//! - **The connections are closed only after the wait for the `Finished` of every daemon.** What [`run_on`] says
//!   about the last figures and about daemons that are free again rests on that order. The wait leaves out a daemon
//!   whose connection has ended, because its `Finished` cannot come any more: of such a daemon there are no last
//!   figures, and nothing says that it is free again.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::Builder;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use arrow::array::RecordBatch;
use bytes::Bytes;
use nautilus_cache::{Cache, Kept};
use nautilus_core::plan::{Constant, Plan};
use nautilus_core::telemetry::Tier;
use nautilus_core::{Error, ErrorKind, Result, Spill};
use nautilus_net::{Connection, Control, Links, LinksConfig, Net, Security, encode_constants};
use nautilus_runtime::{Graph, Limits, Peers, RecorderRegistry, Remote};
use nautilus_store::Store;

use crate::connections::Connections;
use crate::deal::Deal;
use crate::explain::{self, Processes};
use crate::figures::Others;
use crate::memory;
use crate::peers::{self, CacheLinks, Target, Use};
use crate::planner::Outline;
use crate::protocol::{self, Job, Message, VERSION};
use crate::{LOOK, Options, REQUESTS, attended, graph, headers};

/// How long a process tries to connect to a daemon before the run fails: the patience of [`Net::dial`], which says
/// what a dial can take beyond it.
pub(crate) const DIAL_PATIENCE: Duration = Duration::from_secs(30);

/// How long a daemon may take to answer the first message. It answers before it plans anything, so one that takes
/// longer does not work.
const WELCOME_PATIENCE: Duration = Duration::from_secs(30);

/// How long a daemon may take to be ready after this process has planned. It plans at the same time and opens about as
/// many headers, so one that takes longer does not work.
const READY_PATIENCE: Duration = Duration::from_secs(120);

/// How long the caller waits for the last figures of the daemons after a run that ended well.
const FINISHED_PATIENCE: Duration = Duration::from_secs(10);

/// The same after a run that failed. A daemon that has not ended its part by then is left to its own watchdog.
const FAILED_PATIENCE: Duration = Duration::from_secs(2);

/// How long what is in line for the other processes may take to be written before the connections are closed. For
/// a daemon that is the last figures of its part.
pub(crate) const SHUTDOWN_PATIENCE: Duration = Duration::from_secs(5);

/// Hosts that no other machine can dial. `main` refused them with the same words.
const NON_ROUTABLE: [&str; 3] = ["", "0.0.0.0", "::"];

/// The other processes of a run.
#[derive(Clone, Default)]
pub struct Cluster {
    /// The daemons to dial, as (host, port). Empty: the run is one process.
    pub daemons: Vec<(String, u16)>,
    /// How the connections of the run are protected. Every daemon must have been started with the same.
    pub security: Security,
    /// Where the figures of the daemons are put as they arrive.
    pub figures: Arc<Others>,
}

/// [`run`](crate::run) on this process and the daemons of `cluster`: the same arguments, the same result, and the
/// same outputs, which this process writes. With no daemon it is `run`.
///
/// The run fails with the first error of any process. An error of a daemon keeps its kind and has the daemon's name
/// in front. A daemon that never accepts the connection is an error of kind `Io`; one that has the job of another
/// caller, or that closes the connection, is an error of kind `Lost`.
///
/// After `cancel` has returned true the daemons are told to stop. A daemon is free for another run a moment after
/// this has returned, and at once if the run had begun and the daemon has answered within two seconds.
///
/// `registry` records this process. What the daemons record arrives in `cluster.figures` while the run goes on, and
/// once more when it is over.
pub fn run_on(
    document: &str,
    constants: &[Constant],
    options: Options,
    cluster: &Cluster,
    registry: &Arc<RecorderRegistry>,
    cancel: &mut dyn FnMut() -> bool,
) -> Result<Vec<Option<RecordBatch>>> {
    if cluster.daemons.is_empty() {
        return crate::run(document, constants, options, registry, cancel);
    }
    let (limits, spill) = (options.limits()?, options.spill(registry)?);
    registry.begin(limits)?;
    let mut cancel = Asked { cancel, is_asked: false };
    let kept = Arc::new(Kept::new(options.cache_bytes(limits)));
    let result = run_with_daemons(document, constants, limits, &kept, &spill, cluster, registry, &mut cancel);
    // Said already if the run came as far as its connections being in use.
    registry.finish(result.as_ref().err());
    result
}

/// What [`run_on`] would do with the same arguments, as text: the plan of this process, and how the run is dealt to
/// all. It dials the daemons for their threads and their memory limits and closes the connections again, so no
/// daemon starts anything. With no daemon it is [`explain_with_cancel`](crate::explain_with_cancel).
pub fn explain_on(
    document: &str,
    constants: &[Constant],
    options: Options,
    cluster: &Cluster,
    cancel: &mut dyn FnMut() -> bool,
) -> Result<String> {
    if cluster.daemons.is_empty() {
        return crate::explain_with_cancel(document, constants, options, cancel);
    }
    let limits = options.limits()?;
    let mut cancel = Asked { cancel, is_asked: false };
    let net = Arc::new(Net::new(cluster.security.clone())?);
    let welcomes = Start::dial(&net, &cluster.daemons, &run_id())?.welcomes(&mut || cancel.ask())?;
    // The connections are closed here, so no daemon is kept from other work while this process plans.
    let welcomes: Vec<_> = welcomes.into_iter().map(|(welcomed, _)| welcomed).collect();
    let recorder = RecorderRegistry::new(Tier::Counters, 0).store();
    // It reads the headers of its own part alone, for which it needs no other process.
    let cache = Cache::alone(Store::with_recorder(REQUESTS, recorder.clone()));
    let team = Team::new(limits, &welcomes);
    let plan = Plan::from_json(document)?;
    let (deal, planned) = attended(&cache, &mut || cancel.ask(), || {
        let mut outline = Outline::open(&plan, constants, &cache)?;
        let deal = outline.deal(&team.threads)?;
        let planned = outline.plan(&cache, &deal, 0, limits.threads)?;
        Ok((deal, planned))
    })?;
    let (headers, kept) = (headers(recorder.as_deref()), Kept::new(options.cache_bytes(limits)));
    explain::explain_several(&planned.physical, planned.leader, limits, headers, &team.processes(&deal), &kept)
}

#[allow(clippy::too_many_arguments)]
fn run_with_daemons(
    document: &str,
    constants: &[Constant],
    limits: Limits,
    kept: &Arc<Kept>,
    spill: &Arc<dyn Spill>,
    cluster: &Cluster,
    registry: &Arc<RecorderRegistry>,
    cancel: &mut Asked<'_>,
) -> Result<Vec<Option<RecordBatch>>> {
    let plan = Plan::from_json(document)?;
    // The registry has just begun the run, so this is where the time of `run.connected` counts from.
    let began = Instant::now();
    let net = Arc::new(Net::new(cluster.security.clone())?);
    let run = run_id();
    // From here to `Links::start`, an error returns at once: the connections are dropped with what holds them, which
    // is how a daemon learns that there will be no run.
    let welcomes = Start::dial(&net, &cluster.daemons, &run)?.welcomes(&mut || cancel.ask())?;
    registry.waited_for_others(began.elapsed());
    registry.event(Tier::Counters, "run.connected", || {
        vec![("connections", welcomes.len().into()), ("micros", (began.elapsed().as_micros() as u64).into())]
    });
    let (welcomes, connections): (Vec<_>, Vec<_>) = welcomes.into_iter().unzip();
    let team = Team::new(limits, &welcomes);
    let connections = std::iter::once(None).chain(connections.into_iter().map(Some)).collect();
    let connections = Connections::new(team.names.clone(), connections);
    send_jobs(document, constants, &run, &team, &connections, registry)?;

    let waiting = Instant::now();
    let to_caches = connect_caches(&net, &run, &team, &cluster.daemons, cancel)?;
    registry.waited_for_others(waiting.elapsed());
    let store = Store::with_recorder(REQUESTS, registry.store());
    // Kept until the end of this function: the daemons ask this process for headers while they plan.
    let (cache, _cache_links) = CacheLinks::start(store, kept.clone(), 0, to_caches)?;
    let (outline, deal) = attended(&cache, &mut || cancel.ask(), || {
        let mut outline = Outline::open(&plan, constants, &cache)?;
        let deal = outline.deal(&team.threads)?;
        Ok((outline, deal))
    })?;
    connections.post(&Message::Deal { deal: deal.clone(), versions: cache.versions() }.control());

    // The daemons plan at the same time, each its own part. From here on this process does what a run on one process
    // does before its first read.
    let planned = attended(&cache, &mut || cancel.ask(), || outline.plan(&cache, &deal, 0, limits.threads))?;
    let mut plan = planned.physical;
    let need = memory::fit(&mut plan, Some(kept), limits.memory)?;
    need.check(limits.memory)?;
    registry.opens(|| {
        let headers = headers(registry.store().as_deref());
        explain::explain_several(&plan, planned.leader, limits, headers, &team.processes(&deal), kept)
    })?;
    for output in &mut plan.outputs {
        output.sink.open()?;
    }
    let waiting = Instant::now();
    are_ready(&connections, cancel)?;
    registry.waited_for_others(waiting.elapsed());
    registry.event(Tier::Counters, "run.ready", || vec![("micros", (waiting.elapsed().as_micros() as u64).into())]);
    // Before the connections are in use, so that an error here needs nobody to be told.
    let graph = graph(plan, need.fixed(), cache, spill)?;

    let workers = team.roster.len();
    let ended = Arc::new(Ended::new(workers));
    let on_control = {
        let (ended, figures) = (ended.clone(), cluster.figures.clone());
        Box::new(move |process: usize, control: Control| ended.take(process, &control, &figures))
    };
    let links = Links::start(
        &net,
        LinksConfig {
            process: 0,
            connections: connections.into_each(),
            room: need.room(),
            recorder: registry.transport(&team.names),
            names: team.names,
            on_control,
        },
    );
    let result = run_graph(graph, &links, workers, limits, registry, cancel);
    // The runtime has said so already, unless a daemon was lost before it could start.
    registry.finish(result.as_ref().err());
    let returned = Instant::now();
    if result.is_ok() {
        // The sinks have committed, so every daemon has said that it has sent everything.
        links.end();
    }
    let longest = if result.is_ok() { FINISHED_PATIENCE } else { FAILED_PATIENCE };
    ended.wait(longest, &|worker| links.has_ended(worker + 1), cancel);
    links.shutdown(SHUTDOWN_PATIENCE);
    // The wall time of the run has ended, so no other figure has what came after.
    registry.event(Tier::Counters, "run.closed", || {
        vec![("finished", ended.finished().into()), ("micros", (returned.elapsed().as_micros() as u64).into())]
    });
    result
}

/// Connects the cache of this process to that of every daemon. The result has one entry per process.
fn connect_caches(
    net: &Arc<Net>,
    run: &str,
    team: &Team,
    daemons: &[(String, u16)],
    cancel: &mut Asked<'_>,
) -> Result<Vec<Option<Connection>>> {
    let (arrive, arrivals) = channel();
    for (process, address) in (1..).zip(daemons) {
        let name = team.names[process].clone();
        let target = Target { process, name, address: address.clone(), used_for: Use::Cache };
        peers::dial(net, run, 0, target, &arrive);
    }
    let mut must_halt = || cancel.ask().then(|| Error::cancelled("the run was cancelled"));
    let mut connections: Vec<_> = team.names.iter().map(|_| None).collect();
    for (process, _, connection) in peers::arrived(daemons.len(), &arrivals, &mut must_halt)? {
        connections[process] = Some(connection);
    }
    Ok(connections)
}

/// Sends every daemon its job.
fn send_jobs(
    document: &str,
    constants: &[Constant],
    run: &str,
    team: &Team,
    connections: &Connections,
    registry: &RecorderRegistry,
) -> Result<()> {
    let (tier, events) = recording(registry);
    let constants = Bytes::from(encode_constants(constants)?);
    let workers = team.roster.len();
    for process in 1..=workers {
        let job = Job {
            run: run.to_string(),
            process,
            names: team.names.clone(),
            threads: team.threads.clone(),
            roster: team.roster.clone(),
            tier,
            events,
            document: document.to_string(),
        };
        let control = Control { bytes: constants.clone(), ..Message::Job(job).control() };
        connections.get(process)?.post(control).map_err(|error| error.at(&team.names[process]))?;
    }
    Ok(())
}

/// Waits until every daemon is ready.
fn are_ready(connections: &Connections, cancel: &mut Asked<'_>) -> Result<()> {
    let mut stop = || match cancel.ask() {
        true => Err(Error::cancelled("the run was cancelled")),
        false => Ok(()),
    };
    connections.hear(&connections.others(), READY_PATIENCE, &mut stop, &mut |process, message| match message {
        Message::Ready => Ok(()),
        other => Err(unexpected(connections.name(process), &other, "ready")),
    })
}

/// Tells every daemon to go and runs the graph of this process, with the daemons as its other processes.
fn run_graph(
    mut graph: Graph,
    links: &Arc<Links>,
    workers: usize,
    limits: Limits,
    registry: &Arc<RecorderRegistry>,
    cancel: &mut Asked<'_>,
) -> Result<Vec<Option<RecordBatch>>> {
    let go = (1..=workers).try_for_each(|process| links.control(process, Message::Go.control()));
    if let Err(error) = go {
        // Some daemons may have begun. The runtime would tell them of an error, and it never starts.
        Peers::failed(&**links, &error);
        Peers::close(&**links);
        return Err(error);
    }
    let peers: Arc<dyn Peers> = links.clone();
    let attach = links.clone();
    graph.remote = Some(Remote {
        others: workers,
        gathers: nautilus_operators::MERGE,
        commits: true,
        peers,
        attach: Box::new(move |inbound| attach.attach(inbound)),
    });
    nautilus_runtime::run(graph, limits, registry, &mut || cancel.ask())
}

/// The tier of a registry and the number of events its log keeps, which the daemons are told so that every process
/// records as much.
fn recording(registry: &RecorderRegistry) -> (u8, usize) {
    (registry.tier() as u8, registry.event_log_capacity())
}

/// A name for a run that no other run has: the time, this process, and a count of the runs it has made.
fn run_id() -> String {
    static RUNS: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |since| since.as_nanos());
    format!("{nanos:x}-{:x}-{:x}", std::process::id(), RUNS.fetch_add(1, SeqCst))
}

/// The caller's `cancel`, which must not be called again once it has returned true.
struct Asked<'a> {
    cancel: &'a mut dyn FnMut() -> bool,
    is_asked: bool,
}

impl Asked<'_> {
    /// Whether the caller has asked the run to stop, now or before.
    fn ask(&mut self) -> bool {
        self.is_asked = self.is_asked || (self.cancel)();
        self.is_asked
    }
}

/// The processes of a run, as the caller knows them once every daemon has answered. Every list but the roster has one
/// entry per process, the caller first.
struct Team {
    /// `local` for the caller and `worker-<id>@<advertised host>` for a daemon, as on `main`.
    names: Vec<String>,
    threads: Vec<usize>,
    /// The memory limits.
    memory: Vec<u64>,
    /// Per daemon the address of its data listener.
    roster: Vec<(String, u16)>,
}

impl Team {
    fn new(limits: Limits, welcomes: &[Welcomed]) -> Team {
        let names = welcomes.iter().enumerate().map(|(worker, welcomed)| welcomed.name(worker));
        Team {
            names: std::iter::once("local".to_string()).chain(names).collect(),
            threads: std::iter::once(limits.threads).chain(welcomes.iter().map(|welcomed| welcomed.threads)).collect(),
            memory: std::iter::once(limits.memory).chain(welcomes.iter().map(|welcomed| welcomed.memory)).collect(),
            roster: welcomes.iter().map(|welcomed| (welcomed.host.clone(), welcomed.port)).collect(),
        }
    }

    fn processes<'a>(&'a self, deal: &'a Deal) -> Processes<'a> {
        Processes { names: &self.names, threads: &self.threads, memory: &self.memory, deal }
    }
}

/// What a daemon brings to a run, from its [`Message::Welcome`].
struct Welcomed {
    threads: usize,
    memory: u64,
    /// Where the other daemons dial it.
    host: String,
    port: u16,
}

impl Welcomed {
    /// What the daemon is called from now on, in messages and in the figures.
    fn name(&self, worker: usize) -> String {
        format!("worker-{worker}@{}", self.host)
    }
}

/// The first words with the daemons, each on a thread of its own, so that the calling thread can leave one that does not
/// answer.
///
/// A thread dials, says hello, and hands over the connection with what the daemon brings. After this is dropped, a
/// thread that waits for the daemon ends at its next look, and one that dials when the dial is over, which
/// [`Net::dial`] bounds at [`DIAL_PATIENCE`] and 20 seconds. Each drops its connection as it ends.
struct Start {
    /// What each thread has reached, with the worker that it is for.
    greeted: Receiver<(usize, Result<(Welcomed, Connection)>)>,
    workers: usize,
    abandoned: Arc<AtomicBool>,
}

impl Start {
    /// Starts to talk to every daemon of the roster.
    fn dial(net: &Arc<Net>, daemons: &[(String, u16)], run: &str) -> Result<Start> {
        let (tell, greeted) = channel();
        let start = Start { greeted, workers: daemons.len(), abandoned: Arc::default() };
        for (worker, (host, port)) in daemons.iter().enumerate() {
            let talk = Talk {
                net: net.clone(),
                worker,
                host: host.clone(),
                port: *port,
                run: run.to_string(),
                abandoned: start.abandoned.clone(),
            };
            let tell = tell.clone();
            // Nobody listens any more if the caller has given up.
            let greet = move || drop(tell.send((worker, talk.greet())));
            Builder::new().name("nautilus-start".into()).spawn(greet)?;
        }
        Ok(start)
    }

    /// Waits until every daemon has taken part, and returns what each brings and the connection to it, in the order of
    /// the roster. The first error is that of this. `cancel` is called every [`LOOK`].
    fn welcomes(self, cancel: &mut dyn FnMut() -> bool) -> Result<Vec<(Welcomed, Connection)>> {
        let mut welcomes: Vec<_> = (0..self.workers).map(|_| None).collect();
        while welcomes.iter().any(Option::is_none) {
            // The threads themselves give up a daemon that does not answer.
            match self.greeted.recv_timeout(LOOK) {
                Ok((worker, greeted)) => welcomes[worker] = Some(greeted?),
                Err(RecvTimeoutError::Timeout) if cancel() => return Err(Error::cancelled("the run was cancelled")),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(Error::internal("a conversation with a daemon ended without a word"));
                }
            }
        }
        Ok(welcomes.into_iter().flatten().collect())
    }
}

impl Drop for Start {
    fn drop(&mut self) {
        self.abandoned.store(true, SeqCst);
    }
}

/// One conversation of a [`Start`], with the daemon at `host` and `port`.
struct Talk {
    net: Arc<Net>,
    /// The place of the daemon in the roster.
    worker: usize,
    host: String,
    port: u16,
    run: String,
    /// Set when the caller has given up the start of the run.
    abandoned: Arc<AtomicBool>,
}

impl Talk {
    /// Dials the daemon and asks it to take part.
    fn greet(&self) -> Result<(Welcomed, Connection)> {
        let connection = self.net.dial(&self.host, self.port, DIAL_PATIENCE)?;
        // Before the hello, with which the daemon would keep itself for a run that is not to be.
        if self.abandoned.load(SeqCst) {
            return Err(Error::cancelled("the run was cancelled"));
        }
        let name = format!("worker {} at {}:{}", self.worker, self.host, self.port);
        let hello = Message::Hello { version: VERSION.to_string(), run: self.run.clone() };
        connection.send(&hello.control()).map_err(|error| self.closed(error))?;
        match self.answer(&connection, &name)? {
            Message::Welcome { version, .. } if version != VERSION => Err(Error::invalid(format!(
                "{name} runs nautilus {version}, and this process {VERSION}: all processes of a run must have the \
                 same version"
            ))),
            Message::Welcome { host, .. } if NON_ROUTABLE.contains(&&*host) => Err(Error::invalid(format!(
                "worker {} advertised non-routable host '{host}'; set a routable advertise host (its service/DNS \
                 name)",
                self.worker
            ))),
            Message::Welcome { threads, memory, host, port, .. } => {
                Ok((Welcomed { threads, memory, host, port }, connection))
            }
            other => Err(unexpected(&name, &other, "welcome")),
        }
    }

    /// The answer of the daemon to the hello. A refusal is returned as the error that it tells, with `name` in front.
    fn answer(&self, connection: &Connection, name: &str) -> Result<Message> {
        let start = Instant::now();
        loop {
            if self.abandoned.load(SeqCst) {
                return Err(Error::cancelled("the run was cancelled"));
            }
            match connection.receive(LOOK).map_err(|error| self.closed(error))? {
                Some(control) => {
                    return match Message::of(&control, name)? {
                        Message::Refuse { kind, message } => Err(protocol::refused(&kind, message).at(name)),
                        message => Ok(message),
                    };
                }
                None if start.elapsed() >= WELCOME_PATIENCE => {
                    let seconds = WELCOME_PATIENCE.as_secs();
                    return Err(Error::lost(format!("{name} did not answer within {seconds}s")));
                }
                None => {}
            }
        }
    }

    /// What the caller says of a daemon whose connection ends before the daemon takes part: an error of kind `Lost`
    /// that names the daemon by its place in the roster and by the address that was dialed, followed by what
    /// `nautilus_net` says of how the connection ended. Other errors stay as they are.
    fn closed(&self, error: Error) -> Error {
        match error.kind {
            ErrorKind::Lost | ErrorKind::Io => {
                Error::lost(format!("worker {} at {}:{}: {}", self.worker, self.host, self.port, error.message))
            }
            _ => error,
        }
    }
}

fn unexpected(name: &str, message: &Message, due: &str) -> Error {
    Error::internal(format!("{name} said {} where {due} was due", message.name()))
}

/// Which daemons have said that their part of the run is over. A thread of the connections writes it, and the calling
/// thread waits on it.
struct Ended {
    /// Per worker.
    daemons: Mutex<Vec<bool>>,
    changed: Condvar,
}

impl Ended {
    fn new(workers: usize) -> Ended {
        Ended { daemons: Mutex::new(vec![false; workers]), changed: Condvar::new() }
    }

    fn lock(&self) -> MutexGuard<'_, Vec<bool>> {
        self.daemons.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Takes a control that process `process` sent during the run: its figures, which go to `figures`, and with the
    /// last of them the word that it has finished. Never waits for more than a lock that is held for a copy.
    fn take(&self, process: usize, control: &Control, figures: &Others) {
        let Some(worker) = process.checked_sub(1) else { return };
        // A control that is no message, or none that a daemon sends during a run, has nothing that could be used.
        match Message::of(control, "a daemon") {
            Ok(Message::Heartbeat { figures: latest }) => figures.set(worker, latest),
            Ok(Message::Finished { figures: last }) => {
                figures.set(worker, last);
                if let Some(ended) = self.lock().get_mut(worker) {
                    *ended = true;
                }
                self.changed.notify_all();
            }
            _ => {}
        }
    }

    /// How many daemons have said that their part of the run is over.
    fn finished(&self) -> usize {
        self.lock().iter().filter(|ended| **ended).count()
    }

    /// Waits until every daemon has finished or is lost, at most for `patience`. `is_lost` says of a worker whether
    /// its connection has ended, after which the daemon cannot say that it has finished. It is asked every [`LOOK`],
    /// so a daemon that is lost during the wait ends it that much later. The wait also ends when `cancel` says so
    /// for the first time: a run that was cancelled before still waits, because its daemons are stopping and are
    /// free for another run only when they have said so.
    fn wait(&self, patience: Duration, is_lost: &dyn Fn(usize) -> bool, cancel: &mut Asked<'_>) {
        let (end, was_asked) = (Instant::now() + patience, cancel.is_asked);
        let workers = self.lock().len();
        loop {
            let left = end.saturating_duration_since(Instant::now());
            // Not behind the lock: `cancel` is the caller's code, and a thread of the connections needs the lock.
            if left.is_zero() || (!was_asked && cancel.ask()) {
                return;
            }
            // Not behind the lock either: this asks for the lock of a connection, and `Links` holds that lock while it
            // hands over a control that arrived before the run.
            let lost: Vec<bool> = (0..workers).map(is_lost).collect();
            let daemons = self.lock();
            if daemons.iter().zip(&lost).all(|(ended, lost)| *ended || *lost) {
                return;
            }
            drop(self.changed.wait_timeout(daemons, LOOK.min(left)));
        }
    }
}

#[cfg(test)]
mod tests {
    use nautilus_runtime::Snapshot;

    use super::*;
    use crate::figures::Figures;

    #[test]
    fn a_cancel_that_has_said_yes_is_not_asked_again() {
        let mut calls = 0;
        let mut cancel = || {
            calls += 1;
            calls == 2
        };
        let mut asked = Asked { cancel: &mut cancel, is_asked: false };
        let answers = [asked.ask(), asked.ask(), asked.ask(), asked.ask()];
        assert_eq!((answers, calls), ([false, true, true, true], 2));
    }

    #[test]
    fn every_run_has_a_name_of_its_own() {
        assert_ne!(run_id(), run_id());
    }

    #[test]
    fn the_processes_are_named_as_on_main() {
        let welcomed = |host: &str, threads| Welcomed { threads, memory: 1 << 30, host: host.to_string(), port: 4100 };
        let team = Team::new(Limits { threads: 8, memory: 1 << 33 }, &[welcomed("a", 2), welcomed("b.svc", 4)]);
        assert_eq!(team.names, ["local", "worker-0@a", "worker-1@b.svc"]);
        assert_eq!((team.threads, team.memory), (vec![8, 2, 4], vec![1 << 33, 1 << 30, 1 << 30]));
        assert_eq!(team.roster, [("a".to_string(), 4100), ("b.svc".to_string(), 4100)]);
    }

    #[test]
    fn the_wait_for_the_daemons_ends_with_the_last_that_has_finished() {
        let (ended, others) = (Ended::new(2), Others::default());
        let figures = |node: &str| Figures::of(&Snapshot::default(), node);
        let mut never = || false;
        let mut cancel = Asked { cancel: &mut never, is_asked: false };

        // A heartbeat is no end, and process 0 is no daemon.
        ended.take(1, &Message::Heartbeat { figures: figures("worker-0@a") }.control(), &others);
        ended.take(0, &Message::Finished { figures: figures("local") }.control(), &others);
        ended.take(2, &Message::Finished { figures: figures("worker-1@b") }.control(), &others);
        let start = Instant::now();
        ended.wait(Duration::from_millis(300), &|_| false, &mut cancel);
        assert!(start.elapsed() >= Duration::from_millis(300), "one daemon has not finished");

        ended.take(1, &Message::Finished { figures: figures("worker-0@a") }.control(), &others);
        let start = Instant::now();
        ended.wait(Duration::from_secs(60), &|_| false, &mut cancel);
        assert!(start.elapsed() < Duration::from_secs(30));
        let nodes: Vec<_> = others.read().into_iter().map(|figures| figures.node).collect();
        assert_eq!(nodes, ["worker-0@a", "worker-1@b"]);
    }

    #[test]
    fn the_wait_for_the_daemons_leaves_out_one_whose_connection_has_ended() {
        let (ended, others) = (Ended::new(2), Others::default());
        let mut never = || false;
        let mut cancel = Asked { cancel: &mut never, is_asked: false };
        let finished = Message::Finished { figures: Figures::of(&Snapshot::default(), "worker-0@a") };
        ended.take(1, &finished.control(), &others);

        // The second daemon has not finished, and the connection of the first says nothing about the second.
        let start = Instant::now();
        ended.wait(Duration::from_millis(300), &|worker| worker == 0, &mut cancel);
        assert!(start.elapsed() >= Duration::from_millis(300));

        // The connection of the second ends while the caller waits for it.
        let since = Instant::now();
        let is_lost = |worker: usize| worker == 1 && since.elapsed() >= Duration::from_millis(300);
        ended.wait(Duration::from_secs(60), &is_lost, &mut cancel);
        assert!(since.elapsed() >= Duration::from_millis(300) && since.elapsed() < Duration::from_secs(30));
        assert_eq!(ended.finished(), 1, "a daemon that is lost has not said that it has finished");
    }

    #[test]
    fn the_wait_for_the_daemons_ends_when_the_user_asks_for_the_first_time() {
        let ended = Ended::new(1);
        let mut yes = || true;
        let start = Instant::now();
        ended.wait(Duration::from_secs(60), &|_| false, &mut Asked { cancel: &mut yes, is_asked: false });
        assert!(start.elapsed() < Duration::from_secs(30));

        // A run that was cancelled waits for its daemons, which are stopping.
        let mut asked = Asked { cancel: &mut yes, is_asked: true };
        let start = Instant::now();
        ended.wait(Duration::from_millis(300), &|_| false, &mut asked);
        assert!(start.elapsed() >= Duration::from_millis(300));
    }
}
