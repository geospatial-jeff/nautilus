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

mod ended;
mod handshake;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::sync::mpsc::channel;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use arrow::array::RecordBatch;
use bytes::Bytes;
use nautilus_cache::{Cache, Kept};
use nautilus_core::plan::{Constant, Plan};
use nautilus_core::telemetry::Tier;
use nautilus_core::{Error, Result};
use nautilus_net::{Connection, Control, Links, LinksConfig, Net, Security, encode_constants};
use nautilus_runtime::{Graph, Limits, Peers, RecorderRegistry, Remote};
use nautilus_store::Store;

use crate::connections::Connections;
use crate::deal::Deal;
use crate::explain::{self, ProcessInfo, Processes};
use crate::figures::Others;
use crate::peers::{self, CacheLinks, Target, Use};
use crate::planner::Outline;
use crate::protocol::{Job, Message};
use crate::{Options, REQUESTS, attended, check_and_open_registry, graph, headers};

use ended::Ended;
use handshake::{Start, Welcomed};

/// How long a process tries to connect to a daemon before the run fails: the patience of [`Net::dial`], which says
/// what a dial can take beyond it.
pub(crate) const DIAL_PATIENCE: Duration = Duration::from_secs(30);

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
    let limits = options.limits()?;
    registry.begin(limits)?;
    let mut cancel = Asked { cancel, is_asked: false };
    let kept = Arc::new(Kept::new(options.cache_bytes(limits)));
    let result = run_with_daemons(document, constants, limits, &kept, cluster, registry, &mut cancel);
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
        let deal = outline.deal(&team.threads())?;
        let planned = outline.plan(&cache, &deal, 0, limits.threads)?;
        Ok((deal, planned))
    })?;
    let (headers, kept) = (headers(recorder.as_deref()), Kept::new(options.cache_bytes(limits)));
    explain::explain_several(&planned.physical, planned.leader, limits, headers, &team.processes(&deal), &kept)
}

fn run_with_daemons(
    document: &str,
    constants: &[Constant],
    limits: Limits,
    kept: &Arc<Kept>,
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
    let names = team.names();
    let connections = std::iter::once(None).chain(connections.into_iter().map(Some)).collect();
    let connections = Connections::new(names.clone(), connections);
    send_jobs(document, constants, &run, &team, &connections, registry)?;

    let waiting = Instant::now();
    let to_caches = connect_caches(&net, &run, &team, &cluster.daemons, cancel)?;
    registry.waited_for_others(waiting.elapsed());
    let store = Store::with_recorder(REQUESTS, registry.store());
    // Kept until the end of this function: the daemons ask this process for headers while they plan.
    let (cache, _cache_links) = CacheLinks::start(store, kept.clone(), 0, to_caches)?;
    let (outline, deal) = attended(&cache, &mut || cancel.ask(), || {
        let mut outline = Outline::open(&plan, constants, &cache)?;
        let deal = outline.deal(&team.threads())?;
        Ok((outline, deal))
    })?;
    connections.post(&Message::Deal { deal: deal.clone(), versions: cache.versions() }.control());

    // The daemons plan at the same time, each its own part. From here on this process does what a run on one process
    // does before its first read.
    let planned = attended(&cache, &mut || cancel.ask(), || outline.plan(&cache, &deal, 0, limits.threads))?;
    let mut plan = planned.physical;
    let need = check_and_open_registry(&plan, Some(kept), limits, registry, || {
        let headers = headers(registry.store().as_deref());
        explain::explain_several(&plan, planned.leader, limits, headers, &team.processes(&deal), kept)
    })?;
    let waiting = Instant::now();
    are_ready(&connections, cancel)?;
    registry.waited_for_others(waiting.elapsed());
    registry.event(Tier::Counters, "run.ready", || vec![("micros", (waiting.elapsed().as_micros() as u64).into())]);
    for output in &mut plan.outputs {
        output.sink.open()?;
    }
    // Before the connections are in use, so that an error here needs nobody to be told.
    let graph = graph(plan, need.fixed(), cache)?;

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
            recorder: registry.transport(&names),
            names,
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
        let name = team.members[process].name.clone();
        let target = Target { process, name, address: address.clone(), used_for: Use::Cache };
        peers::dial(net, run, 0, target, &arrive);
    }
    let mut must_halt = || cancel.ask().then(|| Error::cancelled("the run was cancelled"));
    let mut connections: Vec<_> = team.members.iter().map(|_| None).collect();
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
    let names = team.names();
    let workers = team.roster.len();
    for process in 1..=workers {
        let job = Job {
            run: run.to_string(),
            process,
            names: names.clone(),
            roster: team.roster.clone(),
            tier,
            events,
            document: document.to_string(),
        };
        let control = Control { bytes: constants.clone(), ..Message::Job(job).control() };
        connections.get(process)?.post(control).map_err(|error| error.at(&names[process]))?;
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
pub(super) struct Asked<'a> {
    pub(super) cancel: &'a mut dyn FnMut() -> bool,
    pub(super) is_asked: bool,
}

impl Asked<'_> {
    /// Whether the caller has asked the run to stop, now or before.
    pub(super) fn ask(&mut self) -> bool {
        self.is_asked = self.is_asked || (self.cancel)();
        self.is_asked
    }
}

/// The processes of a run, as the caller knows them once every daemon has answered. `members` has one entry per
/// process, the caller first.
struct Team {
    /// `local` for the caller and `worker-<id>@<advertised host>` for a daemon, as on `main`.
    members: Vec<ProcessInfo>,
    /// Per daemon the address of its data listener.
    roster: Vec<(String, u16)>,
}

impl Team {
    fn new(limits: Limits, welcomes: &[Welcomed]) -> Team {
        let caller = ProcessInfo { name: "local".to_string(), threads: limits.threads, memory: limits.memory };
        let workers = welcomes.iter().enumerate().map(|(worker, welcomed)| ProcessInfo {
            name: welcomed.name(worker),
            threads: welcomed.threads,
            memory: welcomed.memory,
        });
        Team {
            members: std::iter::once(caller).chain(workers).collect(),
            roster: welcomes.iter().map(|welcomed| (welcomed.host.clone(), welcomed.port)).collect(),
        }
    }

    fn names(&self) -> Vec<String> {
        self.members.iter().map(|process| process.name.clone()).collect()
    }

    fn threads(&self) -> Vec<usize> {
        self.members.iter().map(|process| process.threads).collect()
    }

    fn processes<'a>(&'a self, deal: &'a Deal) -> Processes<'a> {
        Processes { list: &self.members, deal }
    }
}

pub(super) fn unexpected(name: &str, message: &Message, due: &str) -> Error {
    Error::internal(format!("{name} said {} where {due} was due", message.name()))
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
        assert_eq!(team.names(), ["local", "worker-0@a", "worker-1@b.svc"]);
        let memory: Vec<_> = team.members.iter().map(|process| process.memory).collect();
        assert_eq!((team.threads(), memory), (vec![8, 2, 4], vec![1 << 33, 1 << 30, 1 << 30]));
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
