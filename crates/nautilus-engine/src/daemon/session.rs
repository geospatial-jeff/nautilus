//! One caller session inside a worker daemon: hello/welcome handshake, planning, execution, and heartbeats.

use std::sync::Arc;
use std::sync::atomic::Ordering::SeqCst;
use std::thread::Builder;
use std::time::{Duration, Instant};

use bytes::Bytes;
use nautilus_core::plan::Plan;
use nautilus_core::telemetry::Tier;
use nautilus_core::{Error, ErrorKind, Payload, Result, To};
use nautilus_net::{Connection, Control, Links, LinksConfig, Written, decode_constants};
use nautilus_runtime::{Graph, Held, Peers, RecorderRegistry, Remote};
use nautilus_store::Store;

use crate::caller::SHUTDOWN_PATIENCE;
use crate::connections::Connections;
use crate::figures::Figures;
use crate::peers::CacheLinks;
use crate::planner::Outline;
use crate::protocol::{Job, Message, VERSION};
use crate::{LOOK, REQUESTS, attended, check_and_open_registry, graph};

use super::Shared;
use super::mesh::connect;
use super::watchdog::{Flag, SetAtEnd, Slot, Watch};

/// How long a caller that has connected may take to say hello.
const HELLO_PATIENCE: Duration = Duration::from_secs(10);

/// How often a daemon sends its figures during a run.
pub(super) const HEARTBEAT: Duration = Duration::from_millis(500);

/// Why a job ends before its run begins.
pub(super) enum Halt {
    /// The caller's connection has ended, so nobody is there to be told.
    Gone,
    /// The caller is told this error, and its run fails with it.
    Refuse(Error),
}

impl From<Error> for Halt {
    fn from(error: Error) -> Halt {
        Halt::Refuse(error)
    }
}

/// What a job has when it can run.
struct Prepared {
    /// Of this process's part, without [`Graph::remote`].
    graph: Graph,
    /// See `Need::room`.
    room: u64,
    /// The connections of the cache that `graph` has. The other processes may still plan when this one has, and ask it.
    cache_links: CacheLinks,
    /// Of this job. It has begun.
    registry: Arc<RecorderRegistry>,
}

/// A job that every process of the run is ready for.
struct Started<'a> {
    job: Job,
    connections: Connections,
    prepared: Prepared,
    slot: Slot<'a>,
}

/// The thread of one connection of a caller: from its hello to the end of its job, or until it is handed to the job
/// whose cache it is for.
pub(super) fn converse(shared: &Shared, caller: Connection, watch: &Watch) {
    let Some(first) = next(shared, &caller, Some(HELLO_PATIENCE)) else { return };
    let run = match Message::of(&first, caller.peer()) {
        Ok(Message::Hello { version, run }) => match welcome(shared, &caller, &version) {
            true => run,
            false => return,
        },
        _ => return,
    };
    // The caller waits for the other daemons to take part.
    let Some(control) = next(shared, &caller, None) else { return };
    let Ok(Message::Job(job)) = Message::of(&control, caller.peer()) else { return };
    // Another caller may have brought its job since the hello.
    let Some(slot) = Slot::take(&shared.busy) else {
        tracing::warn!(run_id = %job.run, peer = %caller.peer(), "rejected run: daemon busy");
        let _ = caller.send(&Message::refuse(&busy()).control());
        return;
    };
    let others = (1..job.names.len()).map(|_| None);
    let mut connections = Connections::new(job.names.clone(), std::iter::once(Some(caller)).chain(others).collect());
    let prepared = prepare(shared, &job, &run, control.bytes, &mut connections, watch);
    let Ok(caller) = connections.get(0) else { return };
    let prepared = match prepared {
        Ok(prepared) => prepared,
        Err(halt) => {
            slot.free();
            match halt {
                Halt::Refuse(error) => {
                    tracing::warn!(
                        run_id = %job.run,
                        worker = %job.names.get(job.process).map(String::as_str).unwrap_or("worker"),
                        error = %error,
                        "refused run during preparation"
                    );
                    // A caller that has gone meanwhile needs no answer.
                    let _ = caller.send(&Message::refuse(&error).control());
                    // It may be sending the deal now. Wait briefly for the caller to close rather than indefinitely.
                    let deadline = Instant::now() + SHUTDOWN_PATIENCE;
                    while let Some(left) = deadline.checked_duration_since(Instant::now())
                        && !left.is_zero()
                        && next(shared, caller, Some(left)).is_some()
                    {}
                }
                Halt::Gone => {
                    tracing::warn!(run_id = %job.run, peer = %caller.peer(), "caller disconnected during preparation");
                }
            }
            return;
        }
    };
    if caller.send(&Message::Ready.control()).is_err() {
        return;
    }
    // The caller waits for the other daemons now. Anything but its go means that there is no run.
    let waiting = Instant::now();
    let go = next(shared, caller, None);
    prepared.registry.waited_for_others(waiting.elapsed());
    let go = go.map(|control| Message::of(&control, caller.peer()));
    if matches!(go, Some(Ok(Message::Go))) {
        run_part(shared, Started { job, connections, prepared, slot }, watch);
    }
}

/// What a caller is told by a daemon that has the job of another.
fn busy() -> Error {
    Error::lost("this daemon takes part in another run, and in one at a time")
}

/// Answers the hello of a caller of this version with what this daemon brings. `false` if there is no job to come: the
/// caller is of another version or another job has the daemon, which the caller is told, or it has gone. The connection
/// is then closed by whoever drops it.
fn welcome(shared: &Shared, caller: &Connection, version: &str) -> bool {
    if version != VERSION {
        tracing::warn!(
            peer = %caller.peer(),
            daemon_version = VERSION,
            caller_version = version,
            "rejected caller: version mismatch"
        );
        let error = Error::invalid(format!(
            "this daemon runs nautilus {VERSION}, and the calling process {version}: all processes of a run must have \
             the same version"
        ));
        let _ = caller.send(&Message::refuse(&error).control());
        return false;
    }
    // Only looked at: the caller learns before it plans that there is no place for its run now.
    if shared.busy.load(SeqCst) {
        tracing::warn!(peer = %caller.peer(), "rejected caller hello: daemon busy");
        let _ = caller.send(&Message::refuse(&busy()).control());
        return false;
    }
    let welcome = Message::Welcome {
        version: VERSION.to_string(),
        threads: shared.limits.threads,
        memory: shared.limits.memory,
        cores: std::thread::available_parallelism().map_or(1, usize::from),
        host: shared.advertise.clone(),
        port: shared.data.port(),
    };
    caller.send(&welcome.control()).is_ok()
}

/// The next control of the caller. `None` if its connection has ended, if the daemon is told to stop, or after
/// `patience`.
fn next(shared: &Shared, caller: &Connection, patience: Option<Duration>) -> Option<Control> {
    let start = Instant::now();
    loop {
        if shared.stopping.load(SeqCst) || patience.is_some_and(|patience| start.elapsed() >= patience) {
            return None;
        }
        match caller.receive(LOOK) {
            Ok(Some(control)) => return Some(control),
            Ok(None) => {}
            Err(_) => return None,
        }
    }
}

/// Whether a job that prepares its run must give up, and why.
fn interrupted(shared: &Shared, caller: &Connection, watch: &Watch) -> Option<Halt> {
    let halt = if shared.stopping.load(SeqCst) {
        Halt::Refuse(Error::lost("the daemon was stopped"))
    } else if caller.has_ended() {
        Halt::Gone
    } else {
        return None;
    };
    // All that is left for the job is to end.
    watch.watched();
    Some(halt)
}

/// Does all that a job needs before it can run: connects to every other process of the run, and plans its part once the
/// caller has divided it.
///
/// `run` is the run that the caller named in its hello, `constants` are the bytes of the job's control, and
/// `connections` has the caller and gets the other daemons. When this returns, nothing of the job accepts on the data
/// listener any more.
fn prepare(
    shared: &Shared,
    job: &Job,
    run: &str,
    constants: Bytes,
    connections: &mut Connections,
    watch: &Watch,
) -> std::result::Result<Prepared, Halt> {
    let processes = job.names.len();
    let is_whole = (1..processes).contains(&job.process) && job.roster.len() + 1 == processes;
    let Some(tier) = Tier::from_number(job.tier).filter(|_| is_whole && job.run == run) else {
        let addresses = job.roster.len();
        let of = format!("run {} at tier {}, after the hello of run {run}", job.run, job.tier);
        let lists = format!("{processes} names and {addresses} addresses");
        return Err(Error::internal(format!("a job for process {} of {of}, with {lists}", job.process)).into());
    };
    let registry = RecorderRegistry::new(tier, job.events);
    registry.begin(shared.limits)?;
    let plan_began = Instant::now();
    let (prepared, needed_peers) = plan_part(shared, job, constants, registry, connections, watch)?;
    let plan_ms = plan_began.elapsed().as_millis() as u64;
    let began = Instant::now();
    let caller = connections.get(0)?;
    for (process, connection) in connect(shared, job, &needed_peers, &mut || interrupted(shared, caller, watch))? {
        connections.add(process, connection);
    }
    let connect_elapsed = began.elapsed();
    prepared.registry.waited_for_others(connect_elapsed);
    prepared.registry.event(Tier::Counters, "run.connected", || {
        vec![("connections", needed_peers.len().into()), ("micros", (connect_elapsed.as_micros() as u64).into())]
    });
    tracing::info!(
        run_id = %job.run,
        worker = %job.names[job.process],
        processes = job.names.len(),
        peer_connections = needed_peers.len(),
        plan_ms,
        connect_ms = connect_elapsed.as_millis() as u64,
        "run prepared"
    );
    Ok(prepared)
}

/// Waits for the caller's [`Message::Deal`], plans this process's part of it, and builds the graph.
/// Returns the prepared run and the sparse set of worker peers this worker needs to connect to.
fn plan_part(
    shared: &Shared,
    job: &Job,
    constants: Bytes,
    registry: Arc<RecorderRegistry>,
    connections: &Connections,
    watch: &Watch,
) -> std::result::Result<(Prepared, Vec<usize>), Halt> {
    let caller = connections.get(0)?;
    let limits = shared.limits;
    let plan = Plan::from_json(&job.document)?;
    let store = Store::with_recorder(REQUESTS, registry.store());
    crate::configure_store(&store, &plan);
    // Multiplexes cache traffic onto the existing connection to the caller (process 0).
    let (cache, cache_links) =
        CacheLinks::start(store, shared.kept.clone(), job.process, job.names.len(), connections)?;
    let decoded = decode_constants(&constants)?;
    // They can be as large as a raster, and the plan keeps what it needs of the decoded ones.
    drop(constants);

    let waiting = Instant::now();
    let deal = loop {
        if let Some(halt) = interrupted(shared, caller, watch) {
            return Err(halt);
        }
        let said = caller.receive(LOOK).map_err(|_| Halt::Gone)?;
        match said.map(|control| Message::of(&control, caller.peer())).transpose()? {
            None => {}
            Some(Message::Deal { deal, versions }) => {
                cache.learn(versions);
                break deal;
            }
            Some(other) => return Err(Error::internal(format!("{} where deal was due", other.name())).into()),
        }
    };
    registry.waited_for_others(waiting.elapsed());

    let mut halt = None;
    let mut must_halt = || {
        halt = interrupted(shared, caller, watch);
        halt.is_some()
    };
    let planned = attended(&cache, &mut must_halt, || {
        let outline = Outline::open_with(&plan, &decoded, &cache, &deal)?;
        outline.plan(&cache, &deal, job.process, limits.threads)
    });
    if let Some(halt) = halt {
        return Err(halt);
    }
    let planned = planned?;
    let plan = planned.physical;
    let needed_peers = planned.peer_neighbors;
    drop(decoded);
    // No text of the plan: the figures of a daemon carry none, and the caller has that of the whole run.
    let need = check_and_open_registry(&plan, Some(&shared.kept), limits, &registry, || Ok(String::new()))?;
    Ok((Prepared { graph: graph(plan, need.fixed(), cache)?, room: need.room(), cache_links, registry }, needed_peers))
}

/// Runs this process's part of a job to its end, sends the caller the last figures, and closes the connections of
/// the run.
fn run_part(shared: &Shared, started: Started<'_>, watch: &Watch) {
    let Started { job, connections, prepared, slot } = started;
    let Prepared { mut graph, room, cache_links: _cache_links, registry } = prepared;
    // The run must get on from here, or end.
    watch.watched();
    let run_id = job.run.clone();
    let name = job.names[job.process].clone();
    let run_started = Instant::now();
    let others = connections.others().len();
    let links = Links::start(
        &shared.net,
        LinksConfig {
            process: job.process,
            connections: connections.into_each(),
            room,
            recorder: registry.transport(&job.names),
            names: job.names,
            // Nobody says anything to a daemon during a run but on the data path.
            on_control: Box::new(|_, _| {}),
        },
    );
    let outward = Arc::new(Outward { links: links.clone() });
    let attach = links.clone();
    graph.remote = Some(Remote {
        others,
        gathers: nautilus_operators::MERGE,
        commits: false,
        peers: outward.clone(),
        attach: Box::new(move |inbound| attach.attach(inbound)),
    });

    let over = Flag::default();
    let ended = std::thread::scope(|scope| {
        let _over = SetAtEnd(&over);
        let beat = || heartbeat(&registry, &name, &links, &over, || {});
        // A run without this thread sends its figures only at the end.
        let _ = Builder::new().name("nautilus-heartbeat".into()).spawn_scoped(scope, beat);
        nautilus_runtime::run(graph, shared.limits, &registry, &mut || {
            watch.look();
            shared.stopping.load(SeqCst)
        })
    });
    watch.look();
    // The runtime has told the others of an error that began here, and not of one that another process told it.
    // Route through `Outward` so `Cancelled` translates to `Lost("the daemon was stopped")`.
    if let Err(error) = &ended {
        outward.failed(error);
    }
    // How the run ended is also in the registry, from which the last figures are taken. The heartbeats have ended,
    // so these figures are the last that the caller gets.
    let figures = Figures::of(&registry.snapshot(), &name);
    let (mut rows_in, mut bytes_read, mut peak_rss) = (0u64, 0u64, 0u64);
    for row in &figures.instances {
        for (metric, _, val) in &row.counters {
            if metric == "operator.rows_in" && row.operator_id == "scan" {
                rows_in = rows_in.saturating_add(*val);
            } else if metric == "io.bytes_read" {
                bytes_read = bytes_read.saturating_add(*val);
            }
        }
        for (metric, _, levels) in &row.gauges {
            if metric == "memory.resident_bytes" {
                peak_rss = peak_rss.max(levels[2]);
            }
        }
    }
    let wall_ms = run_started.elapsed().as_millis() as u64;
    match &ended {
        Ok(_) => tracing::info!(
            run_id = %run_id,
            worker = %name,
            status = "completed",
            wall_ms,
            rows_in,
            bytes_read,
            peak_rss_mb = peak_rss / 1_000_000,
            "run finished"
        ),
        Err(error) => tracing::error!(
            run_id = %run_id,
            worker = %name,
            status = "failed",
            wall_ms,
            rows_in,
            bytes_read,
            peak_rss_mb = peak_rss / 1_000_000,
            error = %error,
            "run failed"
        ),
    }
    let last = Message::Finished { figures };
    slot.free();
    let _ = links.control(0, last.control());
    watch.look();
    links.shutdown(SHUTDOWN_PATIENCE);
    watch.look();
}

/// Sends the caller the figures of this process every [`HEARTBEAT`], until the run is `over`. A beat is left out
/// while the one before it is not written: the caller uses only the newest figures, and the beats to a caller that
/// does not read would otherwise collect in the line, which has no bound.
pub(super) fn heartbeat(
    registry: &RecorderRegistry,
    name: &str,
    links: &Links,
    over: &Flag,
    mut on_beat: impl FnMut(),
) {
    // Tells when the beat that was sent last is written.
    let mut last: Option<Written> = None;
    while !over.wait(HEARTBEAT) {
        if last.as_ref().is_some_and(|written| written.try_recv().is_err_and(|error| error.is_empty())) {
            continue;
        }
        on_beat();
        let beat = Message::Heartbeat { figures: Figures::of(&registry.snapshot(), name) };
        match links.control_written(0, beat.control()) {
            Ok(written) => last = Some(written),
            // The connection to the caller has ended, and the run ends by that.
            Err(_) => return,
        }
    }
}

/// The way out of a daemon's run: its [`Links`], except for what the others are told when the daemon is stopped.
///
/// The runtime ends a run that is told to stop with an error of kind `Cancelled`, which in the calling process means
/// that its own user stopped the run. A daemon that was stopped is a process that the run has lost, and says so.
struct Outward {
    links: Arc<Links>,
}

impl Peers for Outward {
    fn send(&self, process: usize, to: To, output: usize, payload: Payload, held: Held) -> Result<()> {
        self.links.send(process, to, output, payload, held)
    }

    fn closed(&self) {
        self.links.closed();
    }

    fn done(&self) {
        self.links.done();
    }

    fn failed(&self, error: &Error) {
        match error.kind {
            // Only the stop of this daemon ends its run so. A cancel in the calling process arrives as the error of
            // another process, and such an error is not told on.
            ErrorKind::Cancelled => self.links.failed(&Error::lost("the daemon was stopped")),
            _ => self.links.failed(error),
        }
    }

    fn close(&self) {
        self.links.close();
    }
}
