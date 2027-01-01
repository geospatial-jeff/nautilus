//! The registry of a run's recorders: who writes finds its recorder here, and who reads gets a snapshot of all.
//!
//! It is made before the run by whoever wants to read it, so it is there whatever becomes of the run: a run that
//! fails leaves behind what was counted until then. [`RecorderRegistry::snapshot`] may be called from any thread at
//! any time. It loads the numbers and stops nobody, see [`nautilus_core::telemetry`].
//!
//! A registry holds what one process records. In a run on several processes each has its own, and whoever wants the
//! figures of the whole run puts their snapshots together.

use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use nautilus_core::telemetry::{
    EventLog, EventRecord, GaugeData, InstanceSnapshot, RunRecorder, StoreRecorder, Tier, TransportRecorder, Value,
};
use nautilus_core::{Error, ErrorKind, Rank, Result};

use crate::{Graph, Limits, allocator, memory};

/// How many events a log keeps if nobody says otherwise.
pub const EVENT_LOG_CAPACITY: usize = 1024;

/// How far a run is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(missing_docs)]
pub enum Status {
    /// The registry was made and no run has begun.
    #[default]
    Waiting,
    /// Headers are read. No split is.
    Planning,
    Running,
    Completed,
    Failed,
    Cancelled,
}

impl Status {
    /// As a reader sees it.
    pub fn name(self) -> &'static str {
        match self {
            Status::Waiting => "waiting",
            Status::Planning => "planning",
            Status::Running => "running",
            Status::Completed => "completed",
            Status::Failed => "failed",
            Status::Cancelled => "cancelled",
        }
    }
}

/// All that a registry knows, at one moment. The numbers are described where they are written, in
/// [`nautilus_core::telemetry`].
#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    /// How far the run is.
    pub status: Status,
    /// Microseconds since 1970; 0 while the run waits.
    pub started_at_micros: u64,
    /// Since the start. It stands still once the run is over.
    pub wall_micros: u64,
    /// [`Limits::threads`].
    pub threads: usize,
    /// Cores that this process may use.
    pub cores: usize,
    /// [`Limits::memory`].
    pub memory_limit_bytes: u64,
    /// The names of the outputs in their order, once the run is planned.
    pub outputs: Vec<String>,
    /// What `explain` says about the run, once it is planned.
    pub plan: String,
    /// The instances of all stages in order, then the run, then the store, then in a run on several processes the
    /// transport. Empty if nothing is recorded.
    pub instances: Vec<InstanceSnapshot>,
    /// Oldest first.
    pub events: Vec<EventRecord>,
    /// Events that the log had no room for.
    pub events_dropped: u64,
}

impl Snapshot {
    /// The recorders of a stage, or the one of `run`, `store` or `transport`.
    pub fn of<'a>(&'a self, operator_id: &'a str) -> impl Iterator<Item = &'a InstanceSnapshot> {
        self.instances.iter().filter(move |instance| instance.operator_id == operator_id)
    }
    /// The sum of a counter over the instances of a stage and over its labels.
    pub fn counter(&self, operator_id: &str, name: &str) -> u64 {
        let all = self.of(operator_id).flat_map(|instance| &instance.counters);
        all.filter(|(found, ..)| *found == name).map(|(.., value)| value).sum()
    }
    /// The first gauge of this name.
    pub fn gauge(&self, operator_id: &str, name: &str) -> Option<GaugeData> {
        let mut all = self.of(operator_id).flat_map(|instance| &instance.gauges);
        all.find(|(found, ..)| *found == name).map(|(.., data)| *data)
    }
}

/// See the module.
#[derive(Debug)]
pub struct RecorderRegistry {
    tier: Tier,
    log: Arc<EventLog>,
    /// `None` at [`Tier::Off`]. It is made before the plan, whose headers it counts.
    store: Option<Arc<StoreRecorder>>,
    /// `None` until the run is planned, because only then is it known which instances there are.
    run: OnceLock<Arc<RunRecorder>>,
    /// Empty in a run on one process, and until the other processes of the run are known.
    transport: OnceLock<Arc<TransportRecorder>>,
    facts: Mutex<Facts>,
}

/// What changes a few times in a run and is measured by nobody.
#[derive(Debug, Default)]
struct Facts {
    status: Status,
    started: Option<(Instant, u64)>,
    /// What the process had used of the CPU when the run began.
    cpu: memory::Cpu,
    threads: usize,
    cores: usize,
    memory: u64,
    outputs: Vec<String>,
    plan: String,
    /// How long the process has waited for the others of the run, before its stages started.
    others: Duration,
    /// The time until the stages started, by what it went to: the values of the label `part`. Empty until then.
    planned: Vec<(&'static str, u64)>,
    /// What the engine does, for an error that comes from no stage.
    phase: &'static str,
    /// The instance that failed first, if it was one, and the exception.
    failure: Option<(Option<(usize, usize)>, &'static str)>,
    /// The readings of the last moment.
    end: Option<(u64, [GaugeData; 2], memory::Cpu)>,
}

/// Where an error came from.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Place {
    /// The stage and the instance.
    pub(crate) instance: Option<(usize, usize)>,
    /// `process`, `on_advance`, `read`; that of the registry if empty.
    pub(crate) phase: &'static str,
    /// The split that was handled or read.
    pub(crate) split: Option<Rank>,
    /// The rows of the payload, as far as they were counted.
    pub(crate) rows: Option<u64>,
}

impl RecorderRegistry {
    /// A registry for one run, whose log keeps the last `event_log_capacity` events.
    pub fn new(tier: Tier, event_log_capacity: usize) -> Arc<RecorderRegistry> {
        let log = Arc::new(EventLog::new(tier, event_log_capacity));
        let store = (tier > Tier::Off).then(|| Arc::new(StoreRecorder::new(log.clone())));
        let (run, transport) = (OnceLock::new(), OnceLock::new());
        Arc::new(RecorderRegistry { tier, log, store, run, transport, facts: Mutex::default() })
    }

    /// The recorder for the store, which is made before the run is planned.
    pub fn store(&self) -> Option<Arc<StoreRecorder>> {
        self.store.clone()
    }

    /// The tier up to which this registry records. A run on several processes tells it to the other processes, which
    /// then record as much.
    pub fn tier(&self) -> Tier {
        self.tier
    }

    /// How many events the log keeps, as [`RecorderRegistry::new`] was given it.
    pub fn event_log_capacity(&self) -> usize {
        self.log.capacity()
    }

    /// The recorder of the traffic with the other processes, made at the first call. `None` at [`Tier::Off`]. A run
    /// on one process never calls this, and its snapshot has no such row.
    ///
    /// `names` has one name per process of the run, in their order, as [`TransportRecorder::new`] takes them. Those of
    /// a later call are not looked at.
    pub fn transport(&self, names: &[String]) -> Option<Arc<TransportRecorder>> {
        if self.tier == Tier::Off {
            return None;
        }
        Some(self.transport.get_or_init(|| Arc::new(TransportRecorder::new(names, self.log.clone()))).clone())
    }

    /// Says that a run begins, with its plan. A registry serves one run, because its numbers are never set back.
    pub fn begin(&self, limits: Limits) -> Result<()> {
        let mut facts = self.lock();
        if facts.started.is_some() {
            return Err(Error::invalid("this registry has recorded a run already; make one for each run"));
        }
        facts.started = Some((Instant::now(), self.log.now_micros()));
        facts.cpu = memory::cpu();
        facts.status = Status::Planning;
        facts.phase = "plan";
        facts.threads = limits.threads;
        facts.cores = std::thread::available_parallelism().map_or(1, usize::from);
        facts.memory = limits.memory;
        Ok(())
    }

    /// Adds to the time that this process has waited for the others of the run. For the waits before
    /// [`run`](crate::run); those of the compute threads are counted where they wait.
    pub fn waited_for_others(&self, time: Duration) {
        self.lock().others += time;
    }

    /// Says that the outputs are created now, as the run was planned. `plan` makes the text of the plan, and is called
    /// only if something is recorded.
    pub fn opens(&self, plan: impl FnOnce() -> Result<String>) -> Result<()> {
        let plan = if self.tier > Tier::Off { plan()? } else { String::new() };
        let mut facts = self.lock();
        facts.phase = "open";
        facts.plan = plan;
        Ok(())
    }

    /// Makes the recorders of a graph, `None` if nothing is recorded.
    pub(crate) fn start(&self, graph: &Graph) -> Option<Arc<RunRecorder>> {
        let mut facts = self.lock();
        facts.status = Status::Running;
        facts.phase = "runtime";
        facts.outputs = graph.outputs.iter().map(|output| output.name.clone()).collect();
        let store = self.store.as_ref()?;
        let micros = facts.started.map_or(0, |(started, _)| started.elapsed().as_micros() as u64);
        let (reading, others) = (store.plan_wait_nanos.value() / 1000, facts.others.as_micros() as u64);
        let rest = micros.saturating_sub(reading + others);
        facts.planned = vec![("store", reading), ("process", others), ("compute", rest)];
        let stages = graph.stages.iter().map(|stage| (stage.name, stage.op_class, stage.instances.len()));
        let groups: Vec<_> = graph.outputs.iter().map(|output| output.groups).collect();
        let run = Arc::new(RunRecorder::new(stages, graph.splits.len() as u64, groups.clone(), self.log.clone()));
        run.event(Tier::Counters, "run.planned", || {
            let bytes: u64 = graph.splits.iter().flat_map(|split| &split.reads).map(|read| read.size).sum();
            let groups: u64 = groups.iter().sum();
            vec![
                ("splits", graph.splits.len().into()),
                ("groups", groups.into()),
                ("bytes", bytes.into()),
                ("plan_micros", micros.into()),
            ]
        });
        // It is empty, because a registry begins only once.
        let _ = self.run.set(run.clone());
        Some(run)
    }

    /// Records the error that ends the run. Only the first counts: the others are often its consequence.
    pub(crate) fn failed(&self, place: Place, error: &Error) {
        let mut facts = self.lock();
        self.record_failure(&mut facts, place, error);
    }

    fn record_failure(&self, facts: &mut Facts, place: Place, error: &Error) {
        if facts.failure.is_some() {
            return;
        }
        let exc_type = error.kind.exc_type();
        facts.failure = Some((place.instance, exc_type));
        if error.kind == ErrorKind::Cancelled {
            self.log.record(Tier::Counters, "run", "run.cancelled", Vec::new);
            return;
        }
        let instance = place.instance.and_then(|(stage, at)| self.run.get()?.stages.get(stage)?.instances.get(at));
        let (operator_id, op_class) = instance.map_or(("run", "run"), |i| (i.operator_id(), i.op_class()));
        let subtask_index = instance.map(|i| i.subtask_index());
        self.log.record(Tier::Counters, operator_id, "operator.error", || {
            let mut fields: Vec<(_, Value)> = vec![
                ("operator_id", operator_id.into()),
                ("op_class", op_class.into()),
                ("phase", if place.phase.is_empty() { facts.phase } else { place.phase }.into()),
                ("exc_type", exc_type.into()),
                ("message", error.message.clone().into()),
            ];
            fields.extend(subtask_index.map(|at| ("subtask_index", at.into())));
            fields.extend(place.split.map(|split| ("split", split.into())));
            fields.extend(place.rows.map(|rows| ("batch_rows", rows.into())));
            fields
        });
    }

    /// Says that the run is over. The status, the wall time and the readings of memory and of CPU time stay as they
    /// are at this moment. An event that is recorded afterwards is still kept. Only the first call counts.
    pub fn finish(&self, error: Option<&Error>) {
        let mut facts = self.lock();
        if let Some(error) = error {
            self.record_failure(&mut facts, Place::default(), error);
        }
        if facts.end.is_some() {
            return;
        }
        facts.status = match error {
            None => Status::Completed,
            Some(error) if error.kind == ErrorKind::Cancelled => Status::Cancelled,
            Some(_) => Status::Failed,
        };
        let wall = facts.started.map_or(0, |(started, _)| started.elapsed().as_micros() as u64);
        facts.end = Some((wall, process_bytes(), memory::cpu()));
    }

    /// Records an event of the run, unless it belongs to a higher tier than this registry records. It is for what
    /// happens to a run outside the runtime: the engine records when the processes of a run are connected, and
    /// when their connections are closed. So it can be called before the run is planned and after
    /// [`finish`](RecorderRegistry::finish). `fields` is called only if the event is recorded.
    pub fn event(&self, tier: Tier, name: &'static str, fields: impl FnOnce() -> Vec<(&'static str, Value)>) {
        self.log.record(tier, "run", name, fields);
    }

    /// What is known now.
    pub fn snapshot(&self) -> Snapshot {
        let facts = self.lock();
        let wall = || facts.started.map_or(0, |(at, _)| at.elapsed().as_micros() as u64);
        let (wall_micros, [live, resident], cpu) =
            facts.end.unwrap_or_else(|| (wall(), process_bytes(), memory::cpu()));
        // Of the run alone, and nothing before it has begun.
        let began = facts.started.map(|_| facts.cpu);
        let mut snapshot = Snapshot {
            status: facts.status,
            started_at_micros: facts.started.map_or(0, |(_, at)| at),
            wall_micros,
            threads: facts.threads,
            cores: facts.cores,
            memory_limit_bytes: facts.memory,
            outputs: facts.outputs.clone(),
            plan: facts.plan.clone(),
            ..Snapshot::default()
        };
        let failure = facts.failure;
        let planned = facts.planned.clone();
        drop(facts);
        let Some(store) = &self.store else { return snapshot };
        let empty = || {
            vec![InstanceSnapshot { operator_id: "run", op_class: "run", kind: "run", ..InstanceSnapshot::default() }]
        };
        snapshot.instances = self.run.get().map_or_else(empty, |run| run.read());
        if let Some(run) = snapshot.instances.last_mut() {
            run.level("memory.live_bytes", &[], Some(live));
            run.level("memory.resident_bytes", &[], Some(resident));
            for (part, micros) in planned {
                run.count_with("run.plan_micros", &[("part", part)], micros);
            }
            if let Some(began) = began {
                run.count("run.wall_micros", wall_micros);
                run.count("process.cpu_user_micros", cpu.user.saturating_sub(began.user));
                run.count("process.cpu_kernel_micros", cpu.kernel.saturating_sub(began.kernel));
                if let (Some(now), Some(then)) = (cpu.throttled, began.throttled) {
                    run.count("process.cpu_throttled_micros", now.saturating_sub(then));
                }
            }
        }
        snapshot.instances.push(store.read());
        snapshot.instances.extend(self.transport.get().map(|transport| transport.read()));
        // A run that was cancelled has a cause and no error.
        if let Some((instance, exc_type)) = failure
            && snapshot.status != Status::Cancelled
        {
            let of_stage = instance.and_then(|(stage, at)| Some((self.run.get()?.stages.get(stage)?.operator_id, at)));
            let (operator_id, at) = of_stage.unwrap_or(("run", 0));
            let is_it = |of: &&mut InstanceSnapshot| (of.operator_id, of.subtask_index) == (operator_id, at);
            if let Some(failed) = snapshot.instances.iter_mut().find(is_it) {
                failed.count_if_any("operator.errors", &[("exc_type", exc_type)], 1);
            }
        }
        (snapshot.events, snapshot.events_dropped) = self.log.events();
        snapshot
    }

    fn lock(&self) -> MutexGuard<'_, Facts> {
        self.facts.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// What the process has allocated in large blocks, and what it has in memory: now and at the most. Nobody measures the
/// least, so the level of now stands in its place.
fn process_bytes() -> [GaugeData; 2] {
    let (live, resident) = (allocator::live(), memory::resident_bytes());
    [
        GaugeData { last: live, min: live, max: allocator::peak().max(live) },
        // The two come from different calls, and the peak can be a few percent below a sample.
        GaugeData { last: resident, min: resident, max: memory::peak_resident_bytes().max(resident) },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(registry: &RecorderRegistry) -> Vec<&'static str> {
        registry.snapshot().instances.iter().map(|row| row.operator_id).collect()
    }

    #[test]
    fn only_a_run_on_several_processes_has_the_row_of_the_transport() {
        let registry = RecorderRegistry::new(Tier::Counters, 8);
        assert_eq!(rows(&registry), ["run", "store"]);

        let names = ["local", "worker-0@a"].map(String::from);
        let transport = registry.transport(&names).unwrap();
        transport.peers[1].frames_received.add(3);
        assert_eq!(rows(&registry), ["run", "store", "transport"]);
        let labels = vec![("peer", "worker-0@a".to_string())];
        let frames = ("transport.frames_received", labels, 3);
        assert!(registry.snapshot().of("transport").any(|row| row.counters.contains(&frames)));
        // The same recorder, whatever the names of a later call.
        let again = registry.transport(&[]).unwrap();
        assert!(Arc::ptr_eq(&transport, &again) && again.peers.len() == 2);
    }

    #[test]
    fn a_run_counts_the_cpu_time_of_its_process_from_its_beginning() {
        let registry = RecorderRegistry::new(Tier::Counters, 8);
        let cpu = |registry: &RecorderRegistry| {
            let record = registry.snapshot();
            ["process.cpu_user_micros", "process.cpu_kernel_micros"].map(|name| record.counter("run", name))
        };
        // Long enough for a system that counts CPU time in steps of 10 ms.
        let work = || {
            let start = Instant::now();
            while start.elapsed().as_millis() < 200 {
                std::hint::black_box((0..100_000u64).fold(0, |sum, at| sum ^ at.wrapping_mul(31)));
            }
            start.elapsed().as_micros() as u64
        };
        work();
        // No run has begun, and what the process used before one is not the run's.
        assert!(registry.snapshot().of("run").all(|row| row.counters.is_empty()));
        registry.begin(Limits { threads: 1, memory: 1000 }).unwrap();
        // No upper limit: the threads of other tests are threads of this process.
        let (wall, [user, _]) = (work(), cpu(&registry));
        assert!(user >= wall / 4, "{user} of {wall}");
        registry.finish(None);
        let ended = cpu(&registry);
        work();
        assert_eq!(cpu(&registry), ended);
    }

    #[test]
    fn an_event_is_kept_before_the_run_is_planned_and_after_it_is_over() {
        let registry = RecorderRegistry::new(Tier::Counters, 8);
        registry.begin(Limits { threads: 1, memory: 1000 }).unwrap();
        registry.event(Tier::Counters, "run.connected", || vec![("connections", 2usize.into())]);
        registry.finish(None);
        registry.event(Tier::Counters, "run.closed", || vec![("finished", 2usize.into())]);
        // Of a tier that this registry does not record.
        registry.event(Tier::Full, "split.finished", Vec::new);

        let record = registry.snapshot();
        let events: Vec<_> = record.events.iter().map(|event| (event.operator_id, event.name)).collect();
        assert_eq!(events, [("run", "run.connected"), ("run", "run.closed")]);
        assert_eq!(record.events[1].fields, [("finished", Value::Number(2))]);
        assert_eq!(record.status, Status::Completed);
    }

    #[test]
    fn nothing_records_the_transport_when_recording_is_off() {
        let registry = RecorderRegistry::new(Tier::Off, 8);
        assert!(registry.transport(&["local".to_string()]).is_none());
        assert!(registry.snapshot().instances.is_empty());
    }
}
