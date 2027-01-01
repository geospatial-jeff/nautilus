//! A worker daemon: [`serve`] takes the jobs of calling processes, one at a time, and runs its part of each.
//!
//! Every connection of a caller gets a thread, which follows the messages of `protocol` to the end of the job: it
//! says what the daemon brings, connects to the other processes, plans its part of the job when the caller has divided
//! it, runs it, and sends its figures. What the cache has kept stays for the next job.
//!
//! What must not be broken here:
//!
//! - **One job at a time, and one thread at a time on the data listener.** The job that has the [`Slot`] is the only
//!   one that accepts the connections of other daemons, and it has stopped accepting when it gives the slot up. Two
//!   that accepted at once would take each other's connections and drop them as strangers.
//! - **The slot is taken with the job, and is free before the caller is told that the job is over or refused.** A
//!   caller that only asks what the daemon brings, as `explain` does, keeps no other caller out. A caller that has
//!   heard from every daemon may start its next run at once, and must find them free.
//! - **A job waits without a limit of time only for its caller,** and every such wait ends when the caller's
//!   connection ends or the daemon is told to stop. For another daemon it waits only as long as its caller does.
//! - **A thread that is watched ([`Watch`]) waits for nothing longer than [`ABORT_GRACE`] without a look.** The
//!   watchdog takes a longer silence for a job that does not come back, and ends the process.

use std::cell::Cell;
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{Builder, JoinHandle};
use std::time::{Duration, Instant};

use bytes::Bytes;
use nautilus_cache::Kept;
use nautilus_core::plan::Plan;
use nautilus_core::telemetry::Tier;
use nautilus_core::{Error, ErrorKind, Payload, Result, To};
use nautilus_net::{Connection, Control, Links, LinksConfig, Listener, Net, Security, Written};
use nautilus_net::{decode_constants, must_have_secret};
use nautilus_runtime::{Graph, Held, Limits, Peers, RecorderRegistry, Remote};
use nautilus_store::Store;

use crate::caller::SHUTDOWN_PATIENCE;
use crate::connections::{Connections, GLANCE};
use crate::figures::Figures;
use crate::memory;
use crate::peers::{self, Arrival, CacheLinks, Target, Use};
use crate::planner::Outline;
use crate::protocol::{Job, Message, VERSION};
use crate::{LOOK, Options, REQUESTS, attended, graph};

/// How long a job may take to end once it is told to stop, before the process ends. `main` gave a task as long.
const ABORT_GRACE: Duration = Duration::from_secs(10);

/// How long a caller that has connected may take to say hello.
const HELLO_PATIENCE: Duration = Duration::from_secs(10);

/// How long a connection may take to say which process it is from, and how long one of a caller's cache waits for the
/// job of its run.
const PEER_PATIENCE: Duration = Duration::from_secs(10);

/// How often a daemon sends its figures during a run.
const HEARTBEAT: Duration = Duration::from_millis(500);

/// How often the watchdog looks at the jobs.
const TICK: Duration = Duration::from_millis(250);

/// A daemon: `nautilus worker`.
pub struct Daemon {
    /// Where the caller dials (`--listen`), as host and port. Port 0 is any free port.
    pub listen: (String, u16),
    /// The interface of the data listener (`--bind`), on which the other daemons of a run connect. It gets any free
    /// port.
    pub bind: String,
    /// The host under which other daemons reach the data listener (`--advertise`).
    pub advertise: String,
    /// The threads, the memory and the folder for spilled state of this process, for every job.
    pub options: Options,
    /// How the connections are protected. The callers and the other daemons must have the same.
    pub security: Security,
    /// Called for every heartbeat of a job; returns the hardware row of this process as the JSON of a
    /// `figures::Row`, if there is one.
    pub sample: Option<Box<dyn Fn() -> Option<String> + Send + Sync>>,
    /// Called once with the port that `listen` got, before the first caller is accepted.
    pub on_bound: Option<Box<dyn FnOnce(u16) + Send>>,
}

/// Serves jobs until `stop` returns true. `stop` is called on this thread a few times a second.
///
/// One job runs at a time, and a caller that comes meanwhile is told so and closed: its run fails with an error of
/// kind `Lost`. When `stop` returns true, a job that is under way is cancelled, its caller's run fails with an error
/// of kind `Lost`, and this returns when the job has ended.
///
/// An error of kind `Invalid` if `listen` or `bind` is more than the local machine and there is no secret, and the
/// error of the listener if an address cannot be bound.
///
/// A job that does not end within ten seconds of being told to stop ends the whole process with exit status 1.
pub fn serve(daemon: Daemon, stop: &mut dyn FnMut() -> bool) -> Result<()> {
    let Daemon { listen: (host, port), bind, advertise, options, security, sample, on_bound } = daemon;
    must_have_secret(&host, &security)?;
    must_have_secret(&bind, &security)?;
    let limits = options.limits()?;
    // Every job gets its own. This one says before the first caller comes if the folder cannot be used.
    nautilus_store::spill(options.spill.as_deref(), None)?;
    let net = Arc::new(Net::new(security)?);
    let callers = net.listen(&host, port)?;
    let data = net.listen(&bind, 0)?;
    let shared = Arc::new(Shared {
        net,
        data,
        advertise,
        limits,
        kept: Arc::new(Kept::new(options.cache_bytes(limits))),
        options,
        sample,
        stopping: AtomicBool::new(false),
        busy: AtomicBool::new(false),
        visitors: Mutex::default(),
        watches: Mutex::default(),
        is_over: AtomicBool::new(false),
    });
    let watchdog = {
        let shared = shared.clone();
        Builder::new().name("nautilus-watchdog".into()).spawn(move || watchdog(&shared, &end_the_process))?
    };
    if let Some(on_bound) = on_bound {
        on_bound(callers.port());
    }

    let mut jobs: Vec<JoinHandle<()>> = vec![];
    let outcome = loop {
        if stop() {
            break Ok(());
        }
        jobs.retain(|job| !job.is_finished());
        match callers.accept(LOOK) {
            Ok(None) => {}
            Ok(Some(caller)) => {
                let watch = Arc::new(Watch::default());
                let job = {
                    let (shared, watch) = (shared.clone(), watch.clone());
                    move || {
                        // Also if the thread panics: a watch that is never over would end the process.
                        let _over = Over(&watch);
                        converse(&shared, caller, &watch);
                    }
                };
                // A caller for which there is no thread is closed with the closure that is dropped.
                if let Ok(job) = Builder::new().name("nautilus-job".into()).spawn(job) {
                    jobs.push(job);
                    lock(&shared.watches).push(watch);
                }
            }
            Err(error) => break Err(error),
        }
    };
    shared.stopping.store(true, SeqCst);
    lock(&shared.watches).iter().for_each(|watch| watch.watched());
    for job in jobs {
        // A job that panicked has ended too.
        let _ = job.join();
    }
    shared.is_over.store(true, SeqCst);
    watchdog.thread().unpark();
    let _ = watchdog.join();
    outcome
}

/// Whether a daemon accepts connections at this address: a plain TCP connect within `patience`, which says nothing
/// and is closed again. The daemon does not take it for a caller.
pub fn healthcheck(host: &str, port: u16, patience: Duration) -> bool {
    let (tell, told) = channel();
    let host = host.to_string();
    let connect = move || {
        let is_up = (host.as_str(), port)
            .to_socket_addrs()
            .is_ok_and(|mut addresses| addresses.any(|address| TcpStream::connect_timeout(&address, patience).is_ok()));
        // Nobody listens once the patience is over.
        let _ = tell.send(is_up);
    };
    // On a thread of its own, because nothing limits how long a name takes to resolve.
    let is_started = Builder::new().name("nautilus-healthcheck".into()).spawn(connect).is_ok();
    is_started && told.recv_timeout(patience).unwrap_or(false)
}

/// What the threads of a daemon share.
struct Shared {
    net: Arc<Net>,
    /// Where the other daemons of a run connect.
    data: Listener,
    /// The host under which they reach it.
    advertise: String,
    options: Options,
    limits: Limits,
    /// What the cache keeps, from job to job.
    kept: Arc<Kept>,
    /// See [`Daemon::sample`].
    sample: Option<Box<dyn Fn() -> Option<String> + Send + Sync>>,
    /// Set when the daemon was told to stop. Every wait of a job looks at it.
    stopping: AtomicBool,
    /// Whether a job has the daemon. See [`Slot`].
    busy: AtomicBool,
    visitors: Mutex<Visitors>,
    /// One per thread of a caller that has not ended.
    watches: Mutex<Vec<Arc<Watch>>>,
    /// Set when `serve` returns, for the watchdog.
    is_over: AtomicBool,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The connections that callers have dialed for their caches. They come in where callers do, each on a thread of its
/// own, and may be there before the job that they belong to.
#[derive(Default)]
struct Visitors {
    /// Each with the name of its run and the time when it came.
    waiting: Vec<(String, Connection, Instant)>,
    /// The run whose job waits for its connection now.
    expected: Option<(String, Sender<Arrival>)>,
}

impl Visitors {
    fn came(&mut self, run: String, connection: Connection) {
        match &self.expected {
            Some((expected, arrive)) if *expected == run => drop(arrive.send(of_the_caller(connection))),
            _ => {
                // Those of runs that never sent their job.
                self.waiting.retain(|(_, _, since)| since.elapsed() < PEER_PATIENCE);
                self.waiting.push((run, connection, Instant::now()));
            }
        }
    }

    /// Sends the connection of `run` to `arrive`, now or when it comes.
    fn expect(&mut self, run: &str, arrive: Sender<Arrival>) {
        match self.waiting.iter().position(|(theirs, _, _)| theirs == run) {
            Some(at) => drop(arrive.send(of_the_caller(self.waiting.swap_remove(at).1))),
            None => self.expected = Some((run.to_string(), arrive)),
        }
    }
}

fn of_the_caller(connection: Connection) -> Arrival {
    Arrival { process: 0, used_for: Use::Cache, connection: Ok(connection) }
}

/// The daemon's one place for a job. It is given up once: by [`Slot::free`], or when this is dropped.
struct Slot<'a> {
    busy: &'a AtomicBool,
    is_free: Cell<bool>,
}

impl<'a> Slot<'a> {
    /// The slot, unless another job has it.
    fn take(busy: &'a AtomicBool) -> Option<Slot<'a>> {
        (!busy.swap(true, SeqCst)).then(|| Slot { busy, is_free: Cell::new(false) })
    }

    fn free(&self) {
        // Not twice: the second time it would be the slot of the job that came after.
        if !self.is_free.replace(true) {
            self.busy.store(false, SeqCst);
        }
    }
}

impl Drop for Slot<'_> {
    fn drop(&mut self) {
        self.free();
    }
}

/// Something that happens once, and for which a thread can wait.
#[derive(Default)]
struct Flag {
    is_set: Mutex<bool>,
    changed: Condvar,
}

impl Flag {
    fn set(&self) {
        *lock(&self.is_set) = true;
        self.changed.notify_all();
    }

    /// Waits until it is set, at most for `patience`, and returns whether it is.
    fn wait(&self, patience: Duration) -> bool {
        let waited = self.changed.wait_timeout_while(lock(&self.is_set), patience, |is_set| !*is_set);
        *waited.unwrap_or_else(PoisonError::into_inner).0
    }
}

/// Sets a flag when it is dropped, so that a thread which waits for the flag is not left waiting by a panic.
struct SetAtEnd<'a>(&'a Flag);

impl Drop for SetAtEnd<'_> {
    fn drop(&mut self) {
        self.0.set();
    }
}

/// How the watchdog knows that the thread of a caller is wedged.
///
/// A thread is watched from the moment it is told to stop, and for the whole of its run. While it is watched, it must
/// show at least every [`ABORT_GRACE`] that it gets on ([`Watch::look`]), or end. The runtime looks at its `cancel`
/// a few times a second until the run is told to stop or to end, and not once after that, so a run that is still
/// there ten seconds after its last look has threads that do not come back.
///
/// The time is counted by the watchdog in its own ticks and not read from a clock: a process that was suspended for
/// a minute has not been wedged for a minute.
#[derive(Default)]
struct Watch {
    is_watched: AtomicBool,
    /// Counted up at every sign that the thread gets on.
    looks: AtomicU64,
    /// [`Watch::looks`] at the last tick of the watchdog.
    seen: AtomicU64,
    /// Microseconds of ticks since the looks last changed.
    stale: AtomicU64,
    is_over: AtomicBool,
}

impl Watch {
    /// From now on the thread must look or end. Called again, it is a look.
    fn watched(&self) {
        // First, so that the time counts from now.
        self.look();
        self.is_watched.store(true, SeqCst);
    }

    /// The thread gets on.
    fn look(&self) {
        self.looks.fetch_add(1, SeqCst);
    }

    /// One tick of the watchdog, `passed` after the one before: whether the thread is wedged.
    fn tick(&self, passed: Duration) -> bool {
        let looks = self.looks.load(SeqCst);
        if !self.is_watched.load(SeqCst) || self.seen.swap(looks, SeqCst) != looks {
            self.stale.store(0, SeqCst);
            return false;
        }
        let passed = passed.as_micros() as u64;
        self.stale.fetch_add(passed, SeqCst) + passed >= ABORT_GRACE.as_micros() as u64
    }
}

/// Says that the thread of a watch has ended, when it is dropped.
struct Over<'a>(&'a Watch);

impl Drop for Over<'_> {
    fn drop(&mut self) {
        self.0.is_over.store(true, SeqCst);
    }
}

/// Looks at the threads of all callers every [`TICK`] until the daemon is over, and calls `wedged` for one that is
/// watched and has neither looked nor ended for [`ABORT_GRACE`].
fn watchdog(shared: &Shared, wedged: &dyn Fn()) {
    let mut last = Instant::now();
    while !shared.is_over.load(SeqCst) {
        std::thread::park_timeout(TICK);
        // A tick that comes late counts as two at most: the process may have been suspended, and its threads with it.
        let passed = last.elapsed().min(2 * TICK);
        last = Instant::now();
        let mut watches = lock(&shared.watches);
        watches.retain(|watch| !watch.is_over.load(SeqCst));
        if watches.iter().any(|watch| watch.tick(passed)) {
            wedged();
        }
    }
}

/// What the watchdog does about a job that does not end. Nothing gentler is left: the threads of the job do not
/// come back, and as long as they are there the other processes of the run wait for this one and the daemon closes
/// every later caller.
fn end_the_process() {
    let grace = ABORT_GRACE.as_secs();
    eprintln!("nautilus worker: a job did not end within {grace}s of being told to stop; the process ends");
    std::process::exit(1);
}

/// Why a job ends before its run begins.
enum Halt {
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
    /// See [`Need::room`].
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
fn converse(shared: &Shared, caller: Connection, watch: &Watch) {
    let Some(first) = next(shared, &caller, Some(HELLO_PATIENCE)) else { return };
    let run = match Message::of(&first, caller.peer()) {
        Ok(Message::Hello { version, run }) => match welcome(shared, &caller, &version) {
            true => run,
            false => return,
        },
        Ok(Message::Peer { run, process: 0, cache: true }) => return lock(&shared.visitors).came(run, caller),
        _ => return,
    };
    // The caller waits for the other daemons to take part.
    let Some(control) = next(shared, &caller, None) else { return };
    let Ok(Message::Job(job)) = Message::of(&control, caller.peer()) else { return };
    // Another caller may have brought its job since the hello.
    let Some(slot) = Slot::take(&shared.busy) else {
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
            if let Halt::Refuse(error) = halt {
                // A caller that has gone meanwhile needs no answer.
                let _ = caller.send(&Message::refuse(&error).control());
                // It may be sending the deal now. A connection that is closed under it can lose the refusal, so the
                // caller closes it.
                while next(shared, caller, None).is_some() {}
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
        let error = Error::invalid(format!(
            "this daemon runs nautilus {VERSION}, and the calling process {version}: all processes of a run must have \
             the same version"
        ));
        let _ = caller.send(&Message::refuse(&error).control());
        return false;
    }
    // Only looked at: the caller learns before it plans that there is no place for its run now.
    if shared.busy.load(SeqCst) {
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
    let is_whole =
        (1..processes).contains(&job.process) && job.threads.len() == processes && job.roster.len() + 1 == processes;
    let Some(tier) = Tier::from_number(job.tier).filter(|_| is_whole && job.run == run) else {
        let (threads, addresses) = (job.threads.len(), job.roster.len());
        let of = format!("run {} at tier {}, after the hello of run {run}", job.run, job.tier);
        let lists = format!("{processes} names, {threads} thread counts and {addresses} addresses");
        return Err(Error::internal(format!("a job for process {} of {of}, with {lists}", job.process)).into());
    };
    let registry = RecorderRegistry::new(tier, job.events);
    registry.begin(shared.limits)?;
    let began = Instant::now();
    let caller = connections.get(0)?;
    let mut to_caches: Vec<_> = job.names.iter().map(|_| None).collect();
    for (process, used_for, connection) in connect(shared, job, &mut || interrupted(shared, caller, watch))? {
        match used_for {
            Use::Run => connections.add(process, connection),
            Use::Cache => to_caches[process] = Some(connection),
        }
    }
    registry.waited_for_others(began.elapsed());
    registry.event(Tier::Counters, "run.connected", || {
        vec![("connections", (processes - 2).into()), ("micros", (began.elapsed().as_micros() as u64).into())]
    });
    plan_part(shared, job, constants, registry, connections.get(0)?, to_caches, watch)
}

/// Makes the connections of the job that are still missing: two to every other daemon, and that of the caller's cache.
/// `must_halt` is asked a few times a second, and its answer ends this.
fn connect(
    shared: &Shared,
    job: &Job,
    must_halt: &mut dyn FnMut() -> Option<Halt>,
) -> std::result::Result<Vec<(usize, Use, Connection)>, Halt> {
    let (arrive, arrivals) = channel();
    lock(&shared.visitors).expect(&job.run, arrive.clone());
    for process in job.process + 1..job.names.len() {
        for used_for in [Use::Run, Use::Cache] {
            let (name, address) = (job.names[process].clone(), job.roster[process - 1].clone());
            let target = Target { process, name, address, used_for };
            peers::dial(&shared.net, &job.run, job.process, target, &arrive);
        }
    }
    let abandoned = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let abandoned = &abandoned;
        let lower: Vec<_> = (1..job.process).flat_map(|lower| [(lower, Use::Run), (lower, Use::Cache)]).collect();
        if lower.is_empty() {
            drop(arrive);
        } else {
            let gathering = move || gather(&shared.data, &job.run, lower, abandoned, &arrive);
            // Without the thread the lower daemons would never arrive.
            Builder::new().name("nautilus-gather".into()).spawn_scoped(scope, gathering).map_err(Error::from)?;
        }
        let connected = peers::arrived(2 * (job.names.len() - 2) + 1, &arrivals, must_halt);
        lock(&shared.visitors).expected = None;
        // Also after a success, when the gathering has ended by itself.
        abandoned.store(true, SeqCst);
        connected
    })
}

/// Takes from the data listener the connections `missing` of the daemons that come before this one in the job and dial
/// it, and sends each to `arrive`. Ends when all have come or the job is `abandoned`.
///
/// A connection counts when its first control is the [`Message::Peer`] of this run and it is one that is still
/// missing. Every other is dropped without a word: it is left from a job that was given up, or it is no daemon.
///
/// It waits for the lower daemons without a limit of time. A daemon that cannot dial tells the caller, the caller's
/// run fails, and the job is abandoned.
fn gather(
    data: &Listener,
    run: &str,
    mut missing: Vec<(usize, Use)>,
    abandoned: &AtomicBool,
    arrive: &Sender<Arrival>,
) {
    // Those that have connected and not said who they are, each with the time when it connected.
    let mut silent: Vec<(Connection, Instant)> = vec![];
    while !missing.is_empty() && !abandoned.load(SeqCst) {
        // Shortly if a connection is about to say who it is, so that the start of a run does not wait for a look.
        match data.accept(if silent.is_empty() { LOOK } else { 5 * GLANCE }) {
            Ok(Some(connection)) => silent.push((connection, Instant::now())),
            Ok(None) => {}
            Err(error) => {
                let (process, used_for) = missing[0];
                let _ = arrive.send(Arrival { process, used_for, connection: Err(error) });
                return;
            }
        }
        for (connection, since) in std::mem::take(&mut silent) {
            match connection.receive(GLANCE) {
                Ok(None) if since.elapsed() < PEER_PATIENCE => silent.push((connection, since)),
                Ok(Some(control)) => {
                    let Ok(Message::Peer { run: theirs, process, cache }) = Message::of(&control, connection.peer())
                    else {
                        continue;
                    };
                    let used_for = if cache { Use::Cache } else { Use::Run };
                    let at = missing.iter().position(|lower| *lower == (process, used_for));
                    if let Some(at) = at.filter(|_| theirs == run) {
                        missing.swap_remove(at);
                        let _ = arrive.send(Arrival { process, used_for, connection: Ok(connection) });
                    }
                }
                // Closed, broken, or silent for too long.
                _ => {}
            }
        }
    }
}

/// Waits for the caller's [`Message::Deal`], plans this process's part of it, and builds the graph. `to_caches` are the
/// connections to the caches of the other processes.
///
/// With an error of kind `Memory` the caller is told what the part needs and what the limit of this process is.
fn plan_part(
    shared: &Shared,
    job: &Job,
    constants: Bytes,
    registry: Arc<RecorderRegistry>,
    caller: &Connection,
    to_caches: Vec<Option<Connection>>,
    watch: &Watch,
) -> std::result::Result<Prepared, Halt> {
    let limits = shared.limits;
    let store = Store::with_recorder(REQUESTS, registry.store());
    // Before the wait: another process that has the deal earlier asks this one for headers.
    let (cache, cache_links) = CacheLinks::start(store, shared.kept.clone(), job.process, to_caches)?;
    let plan = Plan::from_json(&job.document)?;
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
    let mut plan = planned?.physical;
    drop(decoded);
    let need = memory::fit(&mut plan, Some(&shared.kept), limits.memory)?;
    need.check(limits.memory)?;
    // No text of the plan: the figures of a daemon carry none, and the caller has that of the whole run.
    registry.opens(|| Ok(String::new()))?;
    Ok(Prepared {
        graph: graph(plan, need.fixed(), cache, &shared.options.spill(&registry)?)?,
        room: need.room(),
        cache_links,
        registry,
    })
}

/// Runs this process's part of a job to its end, sends the caller the last figures, and closes the connections of
/// the run.
fn run_part(shared: &Shared, started: Started<'_>, watch: &Watch) {
    let Started { job, connections, prepared, slot } = started;
    let Prepared { mut graph, room, cache_links: _cache_links, registry } = prepared;
    // The run must get on from here, or end.
    watch.watched();
    let name = job.names[job.process].clone();
    let others = job.names.len() - 1;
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
    let attach = links.clone();
    graph.remote = Some(Remote {
        others,
        gathers: nautilus_operators::MERGE,
        commits: false,
        peers: Arc::new(Outward { links: links.clone() }),
        attach: Box::new(move |inbound| attach.attach(inbound)),
    });

    let over = Flag::default();
    let ended = std::thread::scope(|scope| {
        let _over = SetAtEnd(&over);
        let beat = || heartbeat(shared, &registry, &name, &links, &over);
        // A run without this thread sends its figures only at the end.
        let _ = Builder::new().name("nautilus-heartbeat".into()).spawn_scoped(scope, beat);
        nautilus_runtime::run(graph, shared.limits, &registry, &mut || {
            watch.look();
            shared.stopping.load(SeqCst)
        })
    });
    // The runtime has told the others of an error that began here, and not of one that another process told it.
    // Without this the caller could read the end of this connection before the word of the process that failed,
    // if that word waits behind a payload, and would take this daemon for lost. `Links` says it at most once.
    if let Err(error) = &ended {
        Peers::failed(&*links, error);
    }
    // How the run ended is also in the registry, from which the last figures are taken. The heartbeats have ended,
    // so these figures are the last that the caller gets.
    let last = Message::Finished { figures: figures(shared, &registry, &name) };
    slot.free();
    let _ = links.control(0, last.control());
    links.shutdown(SHUTDOWN_PATIENCE);
}

/// Sends the caller the figures of this process every [`HEARTBEAT`], until the run is `over`. A beat is left out
/// while the one before it is not written: the caller uses only the newest figures, and the beats to a caller that
/// does not read would otherwise collect in the line, which has no bound.
fn heartbeat(shared: &Shared, registry: &RecorderRegistry, name: &str, links: &Links, over: &Flag) {
    // Tells when the beat that was sent last is written.
    let mut last: Option<Written> = None;
    while !over.wait(HEARTBEAT) {
        if last.as_ref().is_some_and(|written| written.try_recv().is_err_and(|error| error.is_empty())) {
            continue;
        }
        let beat = Message::Heartbeat { figures: figures(shared, registry, name) };
        match links.control_written(0, beat.control()) {
            Ok(written) => last = Some(written),
            // The connection to the caller has ended, and the run ends by that.
            Err(_) => return,
        }
    }
}

/// What this process has recorded of its job, with the hardware row if the daemon has a sampler.
fn figures(shared: &Shared, registry: &RecorderRegistry, name: &str) -> Figures {
    let mut figures = Figures::of(&registry.snapshot(), name);
    if let Some(row) = shared.sample.as_ref().and_then(|sample| sample()) {
        figures.add_row(&row);
    }
    figures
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Ticks of the watchdog in [`ABORT_GRACE`].
    const GRACE_TICKS: u128 = ABORT_GRACE.as_millis() / TICK.as_millis();

    #[test]
    fn a_thread_that_is_not_watched_is_never_wedged() {
        let watch = Watch::default();
        assert!((0..2 * GRACE_TICKS).all(|_| !watch.tick(TICK)));
    }

    #[test]
    fn a_watched_thread_that_does_not_look_is_wedged_after_the_grace() {
        let watch = Watch::default();
        watch.watched();
        // The first tick sees that it is watched now, and the grace counts from there.
        assert!((0..GRACE_TICKS).all(|_| !watch.tick(TICK)));
        assert!(watch.tick(TICK));
    }

    #[test]
    fn a_look_starts_the_grace_anew() {
        let watch = Watch::default();
        watch.watched();
        for _ in 0..3 {
            assert!((0..GRACE_TICKS).all(|_| !watch.tick(TICK)));
            watch.look();
        }
        assert!((0..GRACE_TICKS).all(|_| !watch.tick(TICK)));
        assert!(watch.tick(TICK));
    }

    #[test]
    fn a_slot_is_given_up_once() {
        let busy = AtomicBool::new(false);
        let first = Slot::take(&busy).unwrap();
        assert!(Slot::take(&busy).is_none());
        first.free();
        let second = Slot::take(&busy).unwrap();
        // The slot is the second job's now, and the end of the first must not give it away.
        drop(first);
        assert!(Slot::take(&busy).is_none());
        drop(second);
        assert!(Slot::take(&busy).is_some());
    }

    #[test]
    fn a_flag_is_waited_for_until_it_is_set() {
        let flag = Flag::default();
        assert!(!flag.wait(GLANCE));
        std::thread::scope(|scope| {
            scope.spawn(|| flag.set());
            assert!(flag.wait(Duration::from_secs(60)));
        });
        assert!(flag.wait(Duration::ZERO));
    }

    #[test]
    fn a_heartbeat_is_left_out_while_the_one_before_it_is_not_written() {
        let net = Arc::new(Net::new(Security::default()).unwrap());
        // The caller is a socket that reads nothing until this test tells it to.
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let connection = net.dial("127.0.0.1", port, Duration::from_secs(10)).unwrap();
        let (mut caller, _) = listener.accept().unwrap();
        // `sample` is called once for every beat that is made.
        let beats = Arc::new(AtomicU64::new(0));
        let made = beats.clone();
        let shared = Shared {
            data: net.listen("127.0.0.1", 0).unwrap(),
            net: net.clone(),
            advertise: String::new(),
            options: Options::default(),
            limits: Limits { threads: 1, memory: 1 << 30 },
            kept: Arc::new(Kept::new(0)),
            visitors: Mutex::default(),
            sample: Some(Box::new(move || {
                made.fetch_add(1, SeqCst);
                None::<String>
            })),
            stopping: AtomicBool::new(false),
            busy: AtomicBool::new(false),
            watches: Mutex::default(),
            is_over: AtomicBool::new(false),
        };
        let links = Links::start(
            &net,
            LinksConfig {
                process: 1,
                names: ["local", "worker-0@a"].map(String::from).to_vec(),
                connections: vec![Some(connection), None],
                room: 1 << 20,
                recorder: None,
                on_control: Box::new(|_, _| {}),
            },
        );
        // More bytes than the system takes for a socket that nobody reads, so the line stands still behind them.
        links.control(0, Control { text: String::new(), bytes: vec![0; 64 << 20].into() }).unwrap();

        let (registry, over) = (RecorderRegistry::new(Tier::Off, 0), Flag::default());
        std::thread::scope(|scope| {
            // Also when an assertion fails, so that the scope does not wait for the thread for ever.
            let _over = SetAtEnd(&over);
            scope.spawn(|| heartbeat(&shared, &registry, "worker-0@a", &links, &over));
            std::thread::sleep(6 * HEARTBEAT);
            assert_eq!(beats.load(SeqCst), 1, "the first beat is in line, and none is made behind it");

            // The caller reads from now on, and the beats go on. The wait is shorter than the silence that ends a
            // connection, because this caller writes nothing.
            std::thread::spawn(move || std::io::copy(&mut caller, &mut std::io::sink()));
            let start = Instant::now();
            while beats.load(SeqCst) < 3 && start.elapsed() < Duration::from_secs(20) {
                std::thread::sleep(GLANCE);
            }
            links.shutdown(Duration::ZERO);
        });
        assert!(beats.load(SeqCst) >= 3, "{} beats", beats.load(SeqCst));
    }

    #[test]
    fn a_healthcheck_says_whether_something_listens() {
        // Bound and closed again, so that the port is free.
        let port = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap().local_addr().unwrap().port();
        let patience = Duration::from_secs(2);
        assert!(!healthcheck("127.0.0.1", port, patience));
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        assert!(healthcheck("127.0.0.1", listener.local_addr().unwrap().port(), patience));
    }
}
