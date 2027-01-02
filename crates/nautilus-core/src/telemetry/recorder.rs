//! Which instruments there are, who writes them, and the names under which they are read.
//!
//! `src/nautilus/telemetry/catalog.py` has the unit and the meaning of every name here, and a test compares the two.

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::Tier;
use super::model::{Counter, DURATION_US_BUCKETS, EventLog, Gauge, Histogram, InstanceSnapshot, ROWS_BUCKETS, Value};

/// Where the work came from that ended the wait of a compute thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// The store had the bytes of a block.
    Store,
    /// The reader admitted a split of local files, or the run began with nothing to read.
    Reader,
    /// Another process of the run sent a payload or a word.
    Process,
    /// Another compute thread of this process handed it over.
    Thread,
    /// None came any more: the run was over.
    End,
}

impl Origin {
    /// All, in the order of their numbers.
    const ALL: [Origin; 5] = [Origin::Store, Origin::Reader, Origin::Process, Origin::Thread, Origin::End];

    /// The value of the label `ended_by`.
    fn name(self) -> &'static str {
        match self {
            Origin::Store => "store",
            Origin::Reader => "reader",
            Origin::Process => "process",
            Origin::Thread => "thread",
            Origin::End => "end",
        }
    }
}

/// The figures of a run that belong to no single instance, and the recorders of all instances.
#[derive(Debug)]
pub struct RunRecorder {
    /// In the order of the stages.
    pub stages: Vec<StageRecorder>,
    /// Splits that the reader has paid for and asked for. Written by the reader.
    pub splits_admitted: Counter,
    /// Splits of which nothing is under way any more. Written behind the lock of the tracker.
    pub splits_done: Counter,
    /// How often a stage was told that groups are complete.
    pub advances: Counter,
    /// How often the reader waited for memory, and how long. A wait is counted when it is over.
    pub memory_waits: Counter,
    /// See [`RunRecorder::memory_waits`].
    pub memory_wait_nanos: Counter,
    /// By [`Origin`].
    idle_nanos: [Counter; Origin::ALL.len()],
    /// Bytes that are paid for, the fixed ones included. Written behind the lock of the budget.
    pub paid_bytes: Gauge,
    /// What is still paid for after the last thread has ended.
    pub unreturned_bytes: Gauge,
    /// Groups whose state is paid for and that have not closed. The reader adds, the instances of the state stage take
    /// away.
    pub groups_open: Arc<Gauge>,
    splits: u64,
    /// Per output.
    groups: Vec<u64>,
    log: Arc<EventLog>,
}

/// The instances of one stage, and what only all of them together have.
#[derive(Debug)]
pub struct StageRecorder {
    /// The name of the stage.
    pub operator_id: &'static str,
    /// Frames that wait for an instance. Written by whoever sends one or takes one.
    pub queue_depth: Gauge,
    /// The sum of [`InstanceRecorder::state_bytes`]. Its highest level is not the sum of theirs, which they reach at
    /// different times.
    state_bytes: Arc<Gauge>,
    /// One recorder per instance.
    pub instances: Vec<InstanceRecorder>,
}

/// What one instance of a stage has done. Its only writer is the thread that has the instance.
///
/// The alignment is that of the pairs of cache lines that current processors fetch together, so that writing to it
/// takes no line away from the thread that has the next instance.
#[repr(align(128))]
#[derive(Debug)]
pub struct InstanceRecorder {
    /// Payloads received. Each is one call of `Operator::on_data`.
    pub batches_in: Counter,
    /// Their rows. The scan adds those of a split itself, while it decodes.
    pub rows_in: Counter,
    /// Payloads sent on.
    pub batches_out: Counter,
    /// Their rows.
    pub rows_out: Counter,
    /// Bytes of the payloads received and sent on. Counted at [`Tier::Full`].
    pub bytes_in: Counter,
    /// See [`InstanceRecorder::bytes_in`].
    pub bytes_out: Counter,
    /// One per output of the run: a scan works for all of them, an instance of another stage for one or more.
    pub outputs: Box<[OutputRecorder]>,
    advances: Counter,
    /// Nanoseconds, because a call can be shorter than a microsecond and still has to count.
    step_nanos: Counter,
    cpu_nanos: Counter,
    io_wait_nanos: Counter,
    process_micros: Histogram,
    on_advance_micros: Histogram,
    batch_rows: Histogram,
    state_bytes: Gauge,
    of_stage: Arc<Gauge>,
    /// [`RunRecorder::groups_open`], for the stage whose groups the reader counts there; `None` for every other.
    groups_open: Option<Arc<Gauge>>,
    log: Arc<EventLog>,
    operator_id: &'static str,
    op_class: &'static str,
    kind: &'static str,
    subtask_index: usize,
}

/// What an instance has done for one output.
#[derive(Debug, Default)]
pub struct OutputRecorder {
    /// Cells that the filter of the output kept, also those whose key is missing, which add to no group. Written by the
    /// scan.
    pub rows_kept: Counter,
    /// Rows, or cells of an array, that the sink has. A reader finds them after the commit.
    pub rows_written: Counter,
    /// Bytes that the engine has written to files for it.
    pub bytes_written: Counter,
    groups_closed: Counter,
}

impl RunRecorder {
    /// Recorders for the stages, each given as name, class of its operators and number of instances. `groups` has the
    /// number of groups that will close per output.
    ///
    /// The kind of an instance follows from the name of its stage: `source` for `scan`, `sink` for `sink`, and
    /// `one_input` for every other.
    pub fn new(
        stages: impl ExactSizeIterator<Item = (&'static str, &'static str, usize)>,
        splits: u64,
        groups: Vec<u64>,
        log: Arc<EventLog>,
    ) -> Self {
        let groups_open = Arc::new(Gauge::default());
        // A run whose input has no split opens none, and has this level too.
        groups_open.set(0);
        let stage = |(operator_id, op_class, instances): (&'static str, &'static str, usize)| {
            let state_bytes = Arc::new(Gauge::default());
            // Only for the state stage does the reader count a group as open when it admits the group's first split.
            // A merger closes groups of other processes' splits too, which the reader here has never counted.
            let groups_open = (operator_id == "state").then(|| groups_open.clone());
            let instance = |subtask_index| InstanceRecorder {
                batches_in: Counter::default(),
                rows_in: Counter::default(),
                batches_out: Counter::default(),
                rows_out: Counter::default(),
                bytes_in: Counter::default(),
                bytes_out: Counter::default(),
                outputs: groups.iter().map(|_| OutputRecorder::default()).collect(),
                advances: Counter::default(),
                step_nanos: Counter::default(),
                cpu_nanos: Counter::default(),
                io_wait_nanos: Counter::default(),
                process_micros: Histogram::new(DURATION_US_BUCKETS),
                on_advance_micros: Histogram::new(DURATION_US_BUCKETS),
                batch_rows: Histogram::new(ROWS_BUCKETS),
                state_bytes: Gauge::default(),
                of_stage: state_bytes.clone(),
                groups_open: groups_open.clone(),
                log: log.clone(),
                operator_id,
                op_class,
                // Not by the place of the stage: the last stage of a process without sinks is no sink.
                kind: match operator_id {
                    "scan" => "source",
                    "sink" => "sink",
                    _ => "one_input",
                },
                subtask_index,
            };
            let instances = (0..instances).map(instance).collect();
            StageRecorder { operator_id, queue_depth: Gauge::default(), state_bytes, instances }
        };
        RunRecorder {
            stages: stages.map(stage).collect(),
            splits_admitted: Counter::default(),
            splits_done: Counter::default(),
            advances: Counter::default(),
            memory_waits: Counter::default(),
            memory_wait_nanos: Counter::default(),
            idle_nanos: Default::default(),
            paid_bytes: Gauge::default(),
            unreturned_bytes: Gauge::default(),
            groups_open,
            splits,
            groups,
            log,
        }
    }

    /// Records an event of the run.
    pub fn event(&self, tier: Tier, name: &'static str, fields: impl FnOnce() -> Vec<(&'static str, Value)>) {
        self.log.record(tier, "run", name, fields);
    }

    /// Counts the time a compute thread had nothing to do. Written by that thread when the wait is over.
    pub fn was_idle(&self, time: Duration, ended_by: Origin) {
        self.idle_nanos[ended_by as usize].add(time.as_nanos() as u64);
    }

    /// All instances in the order of the stages, then the run itself.
    pub fn read(&self) -> Vec<InstanceSnapshot> {
        let mut all: Vec<_> = self.stages.iter().flat_map(|stage| &stage.instances).map(|i| i.read()).collect();
        let level = |level| Some(super::GaugeData { last: level, min: level, max: level });
        let mut run = InstanceSnapshot { operator_id: "run", op_class: "run", kind: "run", ..Default::default() };
        run.count("run.splits_admitted", self.splits_admitted.value());
        run.count("run.splits_done", self.splits_done.value());
        run.count("run.advances", self.advances.value());
        run.count("memory.waits", self.memory_waits.value());
        run.count("memory.wait_micros", self.memory_wait_nanos.value() / 1000);
        for (origin, nanos) in Origin::ALL.iter().zip(&self.idle_nanos) {
            run.count_if_any("runtime.idle_micros", &[("ended_by", origin.name())], nanos.value() / 1000);
        }
        run.level("run.splits_total", &[], level(self.splits));
        for (output, groups) in self.groups.iter().enumerate() {
            run.level("output.groups_total", &[("output", &output.to_string())], level(*groups));
        }
        run.level("state.groups_open", &[], self.groups_open.data());
        let mut before = "reader";
        for stage in &self.stages {
            let name = stage.operator_id;
            run.level("state.stage_bytes", &[("operator_id", name)], stage.state_bytes.data());
            run.level("edge.queue_depth", &[("edge_dst", name), ("edge_src", before)], stage.queue_depth.data());
            before = name;
        }
        run.level("memory.paid_bytes", &[], self.paid_bytes.data());
        run.level("memory.unreturned_bytes", &[], self.unreturned_bytes.data());
        all.push(run);
        all
    }
}

impl InstanceRecorder {
    /// Stage name of this instance.
    pub fn operator_id(&self) -> &'static str {
        self.operator_id
    }

    /// Operator class name of this instance.
    pub fn op_class(&self) -> &'static str {
        self.op_class
    }

    /// Subtask index of this instance within its stage.
    pub fn subtask_index(&self) -> usize {
        self.subtask_index
    }

    /// Starts to time a call. To be ended by [`Timer::end`].
    pub fn start(&self) -> Timer<'_> {
        Timer { of: self, rows: self.rows_in.value(), wall: Instant::now(), cpu: thread_cpu_nanos() }
    }

    /// Whether the bytes of payloads are counted.
    pub fn counts_bytes(&self) -> bool {
        self.log.tier() >= Tier::Full
    }

    /// Says what the instance holds of open groups now.
    pub fn holds_state(&self, bytes: u64) {
        let before = self.state_bytes.value();
        if bytes == before {
            return;
        }
        self.state_bytes.set(bytes);
        if bytes > before { self.of_stage.add(bytes - before) } else { self.of_stage.sub(before - bytes) }
    }

    /// Counts groups of an output that have closed in this instance: their state was turned into a result, or sent
    /// to the merger of another instance.
    pub fn closed(&self, output: usize, groups: u64) {
        self.outputs[output].groups_closed.add(groups);
        if let Some(open) = &self.groups_open {
            open.sub(groups);
        }
    }

    /// Records an event of this stage.
    pub fn event(&self, tier: Tier, name: &'static str, fields: impl FnOnce() -> Vec<(&'static str, Value)>) {
        self.log.record(tier, self.operator_id, name, fields);
    }

    /// The numbers now.
    pub fn read(&self) -> InstanceSnapshot {
        let mut all = InstanceSnapshot {
            operator_id: self.operator_id,
            op_class: self.op_class,
            kind: self.kind,
            subtask_index: self.subtask_index,
            ..Default::default()
        };
        all.count("operator.batches_in", self.batches_in.value());
        all.count("operator.rows_in", self.rows_in.value());
        all.count("operator.batches_out", self.batches_out.value());
        all.count("operator.rows_out", self.rows_out.value());
        all.count("operator.on_advance_calls", self.advances.value());
        all.count("runtime.step_micros", self.step_nanos.value() / 1000);
        all.count("runtime.cpu_micros", self.cpu_nanos.value() / 1000);
        all.count_if_any("operator.bytes_in", &[], self.bytes_in.value());
        all.count_if_any("operator.bytes_out", &[], self.bytes_out.value());
        all.count_if_any("io.wait_micros", &[], self.io_wait_nanos.value() / 1000);
        for (number, output) in self.outputs.iter().enumerate() {
            let label = [("output", &*number.to_string())];
            all.count_if_any("output.rows_kept", &label, output.rows_kept.value());
            all.count_if_any("output.groups_closed", &label, output.groups_closed.value());
            all.count_if_any("output.rows_written", &label, output.rows_written.value());
            all.count_if_any("output.bytes_written", &label, output.bytes_written.value());
        }
        all.level("state.bytes", &[], self.state_bytes.data());
        all.distribution("operator.process_micros", &self.process_micros);
        all.distribution("operator.on_advance_micros", &self.on_advance_micros);
        all.distribution("operator.batch_rows", &self.batch_rows);
        all
    }
}

/// A call that is under way.
pub struct Timer<'a> {
    of: &'a InstanceRecorder,
    rows: u64,
    wall: Instant,
    cpu: u64,
}

impl Timer<'_> {
    /// What came before was reading a local file, which is not the work of the operator.
    pub fn has_read(&mut self) {
        self.of.io_wait_nanos.add(self.wall.elapsed().as_nanos() as u64);
        (self.wall, self.cpu) = (Instant::now(), thread_cpu_nanos());
    }

    /// Records the call, and returns the rows that it received.
    pub fn end(self, is_advance: bool) -> u64 {
        let (wall, cpu) = (self.wall.elapsed().as_nanos() as u64, thread_cpu_nanos().saturating_sub(self.cpu));
        let rows = self.of.rows_in.value() - self.rows;
        self.of.step_nanos.add(wall);
        self.of.cpu_nanos.add(cpu);
        if is_advance {
            self.of.advances.add(1);
            self.of.on_advance_micros.observe(wall / 1000);
        } else {
            self.of.process_micros.observe(wall / 1000);
            self.of.batch_rows.observe(rows);
        }
        rows
    }
}

/// Time for which this thread had a core. Where it is less than the time that passed, other threads had the core.
fn thread_cpu_nanos() -> u64 {
    let mut time = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: the call fills in the struct.
    if unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut time) } != 0 {
        return 0;
    }
    let secs = u64::try_from(time.tv_sec).unwrap_or(0);
    let nanos = u64::try_from(time.tv_nsec).unwrap_or(0);
    secs.saturating_mul(1_000_000_000).saturating_add(nanos)
}

/// What the store has done, while the run was planned included. The io threads write it, and for local files every
/// thread that reads one: an addition or two per request.
#[derive(Debug)]
pub struct StoreRecorder {
    /// Requests sent, after joining and with those that were sent again. Reads of local files do not count.
    pub requests: Counter,
    /// Requests that were sent again because the attempt before had failed.
    pub repeated: Counter,
    /// Requests that brought no complete answer.
    pub failed: Counter,
    /// Bytes received, or read from local files.
    pub bytes_read: Counter,
    /// Requests that wait for the end of their answer.
    pub in_flight: Gauge,
    /// The most requests that may be open.
    pub capacity: Gauge,
    /// Time that the thread which plans the run waited for headers and listings, from servers and from local files.
    pub plan_wait_nanos: Counter,
    /// Time from sending a request to the last byte of its answer or to its failure.
    pub request_micros: Histogram,
    /// Connections that a request of this store began to open to a server that is addressed by a name. A request
    /// that finds a free connection opens none.
    pub connections: Counter,
    /// Lookups of a server's name that a request of this store started. A request that finds the name known, or
    /// its lookup under way, starts none.
    pub lookups: Counter,
    /// Time from the start of such a lookup until the system answered it.
    pub lookup_micros: Histogram,
    /// Byte ranges that the cache was asked for, by this process and by the others.
    pub cache_gets: Counter,
    /// Those of them that it had.
    pub cache_hits: Counter,
    /// Byte ranges that this process asked another for.
    pub cache_peer_loads: Counter,
    /// Those of them that the other did not give, and that this process then read itself.
    pub cache_peer_errors: Counter,
    /// Bytes that other processes gave.
    pub cache_peer_bytes: Counter,
    /// What the cache keeps.
    pub cache_bytes: Gauge,
    log: Arc<EventLog>,
}

impl StoreRecorder {
    /// One that has recorded nothing.
    pub fn new(log: Arc<EventLog>) -> Self {
        StoreRecorder {
            requests: Counter::default(),
            repeated: Counter::default(),
            failed: Counter::default(),
            bytes_read: Counter::default(),
            in_flight: Gauge::default(),
            capacity: Gauge::default(),
            plan_wait_nanos: Counter::default(),
            request_micros: Histogram::new(DURATION_US_BUCKETS),
            connections: Counter::default(),
            lookups: Counter::default(),
            lookup_micros: Histogram::new(DURATION_US_BUCKETS),
            cache_gets: Counter::default(),
            cache_hits: Counter::default(),
            cache_peer_loads: Counter::default(),
            cache_peer_errors: Counter::default(),
            cache_peer_bytes: Counter::default(),
            cache_bytes: Gauge::default(),
            log,
        }
    }

    /// Records an event of the store.
    pub fn event(&self, tier: Tier, name: &'static str, fields: impl FnOnce() -> Vec<(&'static str, Value)>) {
        self.log.record(tier, "store", name, fields);
    }

    /// The numbers now.
    pub fn read(&self) -> InstanceSnapshot {
        let mut all = InstanceSnapshot { operator_id: "store", op_class: "Store", kind: "store", ..Default::default() };
        all.count("io.requests", self.requests.value());
        all.count("io.requests_repeated", self.repeated.value());
        all.count("io.requests_failed", self.failed.value());
        all.count("io.bytes_read", self.bytes_read.value());
        all.level("io.in_flight", &[], self.in_flight.data());
        all.level("io.capacity", &[], self.capacity.data());
        all.distribution("io.request_micros", &self.request_micros);
        all.count("io.connections", self.connections.value());
        all.count("io.lookups", self.lookups.value());
        all.distribution("io.lookup_micros", &self.lookup_micros);
        all.count("cache.gets", self.cache_gets.value());
        all.count("cache.hits", self.cache_hits.value());
        all.count("cache.peer_loads", self.cache_peer_loads.value());
        all.count("cache.peer_errors", self.cache_peer_errors.value());
        all.count("cache.peer_bytes", self.cache_peer_bytes.value());
        all.level("cache.bytes", &[], self.cache_bytes.data());
        all
    }
}

/// What this process has exchanged with the other processes of a run. Whoever holds the connections writes it, from
/// its own threads: an addition or two per frame.
#[derive(Debug)]
pub struct TransportRecorder {
    /// One per process of the run, in their order. That of this process itself is never written.
    pub peers: Vec<PeerRecorder>,
    log: Arc<EventLog>,
}

/// The traffic with one other process. A frame is one message on the connection: a payload, or a word such as "taken
/// in" or "closed".
#[derive(Debug, Default)]
pub struct PeerRecorder {
    /// Bytes of the frames written to the connection.
    pub bytes_sent: Counter,
    /// Bytes of the frames read from the connection.
    pub bytes_received: Counter,
    /// Frames written to the connection.
    pub frames_sent: Counter,
    /// Frames read from the connection.
    pub frames_received: Counter,
    /// Time spent turning payloads into the bytes of frames.
    pub encode_nanos: Counter,
    /// Time spent turning the bytes of frames into payloads.
    pub decode_nanos: Counter,
    /// Bytes of payloads sent to this peer that it has not taken in yet.
    pub waiting_bytes: Gauge,
    /// The value of the label `peer`.
    name: String,
}

impl TransportRecorder {
    /// One entry per process of the run, in their order; the entry of this process itself stays unused. A name is
    /// the value of the label `peer` under which the figures of that process are read.
    pub fn new(names: &[String], log: Arc<EventLog>) -> TransportRecorder {
        let peers = names.iter().map(|name| PeerRecorder { name: name.clone(), ..PeerRecorder::default() }).collect();
        TransportRecorder { peers, log }
    }

    /// Records an event of the traffic between processes.
    pub fn event(&self, tier: Tier, name: &'static str, fields: impl FnOnce() -> Vec<(&'static str, Value)>) {
        self.log.record(tier, "transport", name, fields);
    }

    /// The numbers now, as one row in which every series has the label `peer`. A peer with which nothing was
    /// exchanged is left out, and with it the entry of this process.
    pub fn read(&self) -> InstanceSnapshot {
        let mut all = InstanceSnapshot {
            operator_id: "transport",
            op_class: "Transport",
            kind: "transport",
            ..Default::default()
        };
        for peer in &self.peers {
            let traffic = [&peer.bytes_sent, &peer.bytes_received, &peer.frames_sent, &peer.frames_received];
            let [bytes_sent, bytes_received, frames_sent, frames_received] = traffic.map(Counter::value);
            if bytes_sent + bytes_received + frames_sent + frames_received == 0 {
                continue;
            }
            let labels = [("peer", peer.name.as_str())];
            // All of them, also those that are 0, so that a peer with traffic has the same series in every snapshot.
            all.count_with("transport.bytes_sent", &labels, bytes_sent);
            all.count_with("transport.bytes_received", &labels, bytes_received);
            all.count_with("transport.frames_sent", &labels, frames_sent);
            all.count_with("transport.frames_received", &labels, frames_received);
            all.count_with("transport.encode_micros", &labels, peer.encode_nanos.value() / 1000);
            all.count_with("transport.decode_micros", &labels, peer.decode_nanos.value() / 1000);
            all.level("transport.waiting_bytes", &labels, peer.waiting_bytes.data());
        }
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(stages: &[(&'static str, &'static str, usize)]) -> RunRecorder {
        let log = Arc::new(EventLog::new(Tier::Counters, 8));
        RunRecorder::new(stages.iter().copied(), 0, vec![1], log)
    }

    #[test]
    fn the_kind_of_an_instance_follows_the_name_of_its_stage() {
        // A process without sinks: its last stage compresses and writes nothing.
        let stages = [("scan", "Scan", 2), ("state", "Keeper", 1), ("merge", "Merger", 1), ("encode", "Encode", 2)];
        let kinds: Vec<_> = run(&stages).read().iter().map(|row| (row.operator_id, row.kind)).collect();
        let expected = [
            ("scan", "source"),
            ("scan", "source"),
            ("state", "one_input"),
            ("merge", "one_input"),
            ("encode", "one_input"),
            ("encode", "one_input"),
            ("run", "run"),
        ];
        assert_eq!(kinds, expected);
        let with_sinks = run(&[("scan", "Scan", 1), ("encode", "Encode", 1), ("sink", "Write", 1)]);
        assert_eq!(with_sinks.read()[2].kind, "sink");
    }

    #[test]
    fn a_merger_closes_groups_that_the_reader_never_counted_as_open() {
        let recorder = run(&[("scan", "Scan", 1), ("state", "Keeper", 1), ("merge", "Merger", 1)]);
        recorder.groups_open.add(1);
        recorder.stages[1].instances[0].closed(0, 1);
        // In a debug build a level below 0 would panic here.
        recorder.stages[2].instances[0].closed(0, 1);
        assert_eq!(recorder.groups_open.value(), 0);
        let closed = |stage: usize| recorder.stages[stage].instances[0].read().counters;
        let of_output = ("output.groups_closed", vec![("output", "0".to_string())], 1);
        assert!(closed(1).contains(&of_output) && closed(2).contains(&of_output));
    }

    #[test]
    fn only_peers_with_traffic_are_read() {
        let names = ["local", "worker-0@a", "worker-1@b"].map(String::from);
        let log = Arc::new(EventLog::new(Tier::CountersPlusEvents, 8));
        let recorder = TransportRecorder::new(&names, log.clone());
        assert_eq!(recorder.peers.len(), 3);
        let row = recorder.read();
        assert_eq!((row.operator_id, row.op_class, row.kind), ("transport", "Transport", "transport"));
        assert!(row.counters.is_empty() && row.gauges.is_empty());

        let peer = &recorder.peers[2];
        peer.frames_sent.add(2);
        peer.bytes_sent.add(300);
        peer.encode_nanos.add(4_500);
        peer.waiting_bytes.add(200);
        peer.waiting_bytes.sub(200);
        let row = recorder.read();
        let labels = vec![("peer", "worker-1@b".to_string())];
        let expected = [
            ("transport.bytes_sent", 300),
            ("transport.bytes_received", 0),
            ("transport.frames_sent", 2),
            ("transport.frames_received", 0),
            ("transport.encode_micros", 4),
            ("transport.decode_micros", 0),
        ];
        assert_eq!(row.counters, expected.map(|(name, value)| (name, labels.clone(), value)));
        let waiting = super::super::GaugeData { last: 0, min: 0, max: 200 };
        assert_eq!(row.gauges, [("transport.waiting_bytes", labels, waiting)]);

        recorder.event(Tier::CountersPlusEvents, "tick", || vec![("peer", "worker-1@b".into())]);
        let (events, _) = log.events();
        assert_eq!((events[0].operator_id, events[0].name), ("transport", "tick"));
    }
}
