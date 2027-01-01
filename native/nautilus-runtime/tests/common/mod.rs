//! Random graphs that check from inside what the runtime promises to operators.
//!
//! Every split carries a few values for every output, divided among its blocks. A value passes the stages that its
//! output visits; some of them keep it until its group closes and some send it on at once, and the last stage keeps it
//! as the result. A [`Ledger`] notes every payload from the moment it is sent until its handler returns, so an operator
//! that is told to advance can see whether the runtime was right to tell it.

#![allow(dead_code)] // each test file compiles this module for itself

pub mod server;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use arrow::array::{RecordBatch, UInt64Array};
use nautilus_cache::Cache;
use nautilus_core::physical::{Place, StateCost};
use nautilus_core::telemetry::Tier;
use nautilus_core::*;
use nautilus_runtime::{Graph, GraphOutput, Limits, RecorderRegistry, Snapshot, Status};
use nautilus_store::Store;
use proptest::prelude::*;

/// What the sinks of a run published.
pub type Tables = Vec<Option<RecordBatch>>;

/// Runs a graph with everything recorded, and returns the record with the result.
pub fn run(graph: Graph, limits: Limits, cancel: &mut dyn FnMut() -> bool) -> (Result<Tables>, Snapshot) {
    // So few events that the allocator, which counts large blocks, does not see the log.
    let registry = RecorderRegistry::new(Tier::Full, 100);
    let result = nautilus_runtime::run(graph, limits, &registry, cancel);
    (result, registry.snapshot())
}

/// What an output does with its values in a stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Visit {
    /// They go past it, straight to a later stage.
    Skip,
    Pass,
    /// They stay there until their group closes.
    Hold,
}

/// How the groups of an output follow each other in the order of the splits.
#[derive(Clone, Copy, Debug)]
pub enum Order {
    OneByOne,
    /// Neighbours overlap: a week goes on after the first scenes of the next month's.
    Overlapping,
    Random,
}

#[derive(Clone, Debug)]
pub struct Output {
    pub order: Order,
    pub groups: u32,
    /// For the scan and the stages in the middle.
    pub visits: Vec<Visit>,
    /// Bytes that every instance pays for each group where the output is held.
    pub share: u64,
}

#[derive(Clone, Copy, Debug)]
pub enum How {
    Error,
    Panic,
}

/// Something goes wrong in an instance after it has handled `after` calls.
#[derive(Clone, Copy, Debug)]
pub struct Fault {
    pub stage: usize,
    pub instance: usize,
    pub after: usize,
    pub how: How,
}

/// A graph and how it runs. It has no key in any output where all visits hold only one group.
#[derive(Clone, Debug)]
pub struct Job {
    pub threads: usize,
    pub scans: usize,
    /// Whether the stage is keyed, and its instances. The scan comes before them and the sinks, one per output, after.
    pub middle: Vec<(bool, usize)>,
    pub outputs: Vec<Output>,
    pub splits: usize,
    /// The longest time that an operator, and the server, takes for something.
    pub delay_us: u64,
    /// Whether the splits are read from a server, which answers in any order, and how many requests may be open.
    pub remote: Option<usize>,
    pub fixed_bytes: u64,
    pub seed: u64,
    pub fault: Option<Fault>,
}

pub fn jobs() -> impl Strategy<Value = Job> {
    let visit = prop::sample::select(vec![Visit::Skip, Visit::Pass, Visit::Hold]);
    let order = prop::sample::select(vec![Order::OneByOne, Order::Overlapping, Order::Random]);
    let output = (order, 1u32..9, prop::collection::vec(visit, 5), 0u64..50);
    let output = output.prop_map(|(order, groups, visits, share)| Output { order, groups, visits, share });
    let size = (1usize..12, 1usize..9, prop::collection::vec((any::<bool>(), 1usize..5), 0..5), 0usize..50);
    let how = (prop::sample::select(vec![0u64, 50, 400]), prop::option::weighted(0.3, 1usize..6), 0u64..1000);
    (size, prop::collection::vec(output, 1..4), how, any::<u64>()).prop_map(
        |((threads, scans, middle, splits), mut outputs, (delay_us, remote, fixed_bytes), seed)| {
            outputs.iter_mut().for_each(|output| output.visits.truncate(1 + middle.len()));
            Job { threads, scans, middle, outputs, splits, delay_us, remote, fixed_bytes, seed, fault: None }
        },
    )
}

/// A number that depends on all of `parts` and looks random.
pub fn mix(parts: &[u64]) -> u64 {
    parts.iter().fold(0x9e37_79b9_7f4a_7c15, |all, part| {
        let n = (all ^ part).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let n = (n ^ (n >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        n ^ (n >> 31)
    })
}

impl Job {
    /// The number of stages between the scan and the sinks, plus one: where the sinks are.
    pub fn sink(&self) -> usize {
        self.middle.len() + 1
    }

    pub fn instances(&self, stage: usize) -> usize {
        match stage {
            0 => self.scans,
            stage if stage == self.sink() => self.outputs.len(),
            stage => self.middle[stage - 1].1,
        }
    }

    fn group(&self, output: usize, rank: usize) -> u32 {
        let Output { order, groups, .. } = self.outputs[output];
        let even = (rank * groups as usize / self.splits) as u32;
        let random = mix(&[self.seed, output as u64, rank as u64]) as u32;
        match order {
            Order::OneByOne => even,
            Order::Overlapping => even.saturating_sub(random % 2),
            Order::Random => random % groups,
        }
    }

    /// The first rank of every group of an output, and the one after its last.
    fn spans(&self, output: usize) -> BTreeMap<u32, (Rank, Rank)> {
        let mut spans = BTreeMap::new();
        for rank in 0..self.splits {
            spans.entry(self.group(output, rank)).or_insert((rank as Rank, 0)).1 = rank as Rank + 1;
        }
        spans
    }

    fn values(&self, output: usize, rank: usize) -> Vec<u64> {
        (0..mix(&[self.seed, output as u64, rank as u64, 1]) % 4).map(|n| rank as u64 * 8 + n).collect()
    }

    /// The number of blocks of a split.
    fn blocks(&self, rank: usize) -> usize {
        1 + mix(&[self.seed, rank as u64]) as usize % 3
    }

    fn split(&self, rank: usize) -> Split {
        let random = |n: u64, most| mix(&[self.seed, rank as u64, n]) % most;
        let blocks = self.blocks(rank) as u64;
        let part = |n| {
            let start = random(n, 100_000);
            ReadRange::part(server::address(self.delay_us, rank, n), start..start + 1 + random(n + 10, 5000))
        };
        let reads = self.remote.iter().flat_map(|_| (2..2 + blocks * (1 + random(2, 3))).map(part)).collect();
        Split { item: rank as u32, blocks: (0..blocks as u32).collect(), reads, decoded_bytes: random(1, 200) }
    }

    fn state(&self) -> Vec<StateCost> {
        let mut costs = vec![];
        for (at, output) in self.outputs.iter().enumerate() {
            let held = output.visits.iter().enumerate().filter(|(_, visit)| **visit == Visit::Hold);
            let bytes = held.map(|(stage, _)| self.instances(stage) as u64 * output.share).sum();
            costs.extend(self.spans(at).into_values().map(|(opens, closes)| StateCost { opens, closes, bytes }));
        }
        costs
    }

    /// The largest sum of a split and the state that is open with it, found by trying every rank.
    pub fn smallest_limit(&self) -> u64 {
        let state = self.state();
        let open =
            |rank: Rank| state.iter().filter(|s| (s.opens..s.closes).contains(&rank)).map(|s| s.bytes).sum::<u64>();
        let needed = (0..self.splits).map(|rank| open(rank as Rank) + self.split(rank).cost());
        self.fixed_bytes + needed.max().unwrap_or(0)
    }

    pub fn graph(&self) -> (Graph, Arc<Mutex<Ledger>>) {
        let blocks = |rank| (0..self.blocks(rank)).map(move |index| (rank as Rank, index));
        let ledger = Ledger {
            blocks: (0..self.splits).flat_map(blocks).collect(),
            advanced: (0..=self.sink()).map(|stage| vec![None; self.instances(stage)]).collect(),
            ..Ledger::default()
        };
        let (job, ledger) = (Arc::new(self.clone()), Arc::new(Mutex::new(ledger)));
        let spans: Arc<[_]> = (0..self.outputs.len()).map(|output| self.spans(output)).collect();
        let node = |stage, number| Node {
            job: job.clone(),
            ledger: ledger.clone(),
            spans: spans.clone(),
            stage,
            number,
            passed: None,
            calls: 0,
            held: vec![BTreeMap::new(); self.outputs.len()],
        };
        let stages = (0..=self.sink()).map(|stage| Stage {
            name: STAGES[stage],
            op_class: "Node",
            keyed: stage == self.sink() || (stage > 0 && self.middle[stage - 1].0),
            instances: (0..self.instances(stage)).map(|number| Box::new(node(stage, number)) as _).collect(),
        });
        let graph = Graph {
            splits: (0..self.splits).map(|rank| self.split(rank)).collect(),
            stages: stages.collect(),
            closes: spans.iter().flat_map(|spans| spans.values().map(|(_, closes)| *closes)).collect(),
            state: self.state(),
            fixed_bytes: self.fixed_bytes,
            outputs: vec![GraphOutput::default(); self.outputs.len()],
            cache: Cache::alone(Store::new(self.remote.unwrap_or(1))),
            remote: None,
        };
        (graph, ledger)
    }

    /// Checks that every value is in the result of its group once and nothing else is, that nothing is left over, and
    /// that the record says the same.
    pub fn check(&self, tables: &Tables, record: &Snapshot, ledger: &Mutex<Ledger>) {
        self.check_record(record);
        for (output, table) in tables.iter().enumerate() {
            let table = table.as_ref().expect("a table per output");
            let column = |at: usize| table.column(at).as_any().downcast_ref::<UInt64Array>().unwrap().values().to_vec();
            let mut found: Vec<_> = column(1).into_iter().zip(column(0)).collect();
            found.sort();
            let of_rank =
                |rank| self.values(output, rank).into_iter().map(move |v| (v, self.group(output, rank) as u64));
            assert_eq!(found, (0..self.splits).flat_map(of_rank).collect::<Vec<_>>(), "output {output}");
        }
        let ledger = lock(ledger);
        assert!(ledger.under_way.is_empty() && ledger.blocks.is_empty());
        assert_eq!(ledger.commits, self.outputs.len());
        assert!(ledger.advanced.iter().flatten().all(|mark| *mark == Some(self.splits as Rank)));
        let instances = |stage| record.of(STAGES[stage]).count();
        assert!((0..=self.sink()).all(|stage| instances(stage) == self.instances(stage)));
        assert_eq!(self.sum(record, "operator.batches_in"), ledger.sent + self.all_blocks());
    }

    fn all_blocks(&self) -> u64 {
        (0..self.splits).map(|rank| self.blocks(rank) as u64).sum()
    }

    /// The sum of a counter over all stages.
    fn sum(&self, record: &Snapshot, name: &str) -> u64 {
        (0..=self.sink()).map(|stage| record.counter(STAGES[stage], name)).sum()
    }

    /// Checks what holds in the record of every run that has succeeded.
    fn check_record(&self, record: &Snapshot) {
        let splits = self.splits as u64;
        assert_eq!(record.status, Status::Completed);
        assert_eq!(record.gauge("run", "memory.unreturned_bytes").unwrap().last, 0);
        assert_eq!(record.gauge("run", "run.splits_total").unwrap().last, splits);
        assert_eq!(["run.splits_admitted", "run.splits_done"].map(|name| record.counter("run", name)), [splits; 2]);
        assert_eq!(record.gauge("run", "state.groups_open").unwrap().last, self.state().len() as u64);
        // A block comes from the reader, and all else from an operator.
        let sent = self.sum(record, "operator.batches_out") + self.all_blocks();
        assert_eq!(self.sum(record, "operator.batches_in"), sent);
        assert_eq!(self.sum(record, "operator.errors"), 0);
        let queues = record.of("run").flat_map(|run| &run.gauges).filter(|(name, ..)| *name == "edge.queue_depth");
        assert!(queues.map(|(.., depth)| depth).all(|depth| depth.last == 0));
        assert_eq!(
            record.events.len() as u64 + record.events_dropped,
            1 + splits + record.counter("run", "memory.waits")
        );
    }
}

/// The names of the stages of a [`Job`], of which it uses the first.
pub const STAGES: [&str; 7] = ["scan", "one", "two", "three", "four", "five", "six"];

/// An operator made of two functions.
struct Calls<D, A>(D, A);
impl<D, A> Operator for Calls<D, A>
where
    D: FnMut(Payload, &dyn Out) -> Result<()> + Send,
    A: FnMut(Rank, &dyn Out) -> Result<()> + Send,
{
    fn on_data(&mut self, _: usize, payload: Payload, out: &dyn Out) -> Result<()> {
        self.0(payload, out)
    }
    fn on_advance(&mut self, mark: Rank, out: &dyn Out) -> Result<()> {
        self.1(mark, out)
    }
}

/// See [`Calls`].
pub fn operator(
    on_data: impl FnMut(Payload, &dyn Out) -> Result<()> + Send + 'static,
    on_advance: impl FnMut(Rank, &dyn Out) -> Result<()> + Send + 'static,
) -> Box<dyn Operator> {
    Box::new(Calls(on_data, on_advance))
}

/// A scan, and sinks if there are any, over splits that read `reads`.
pub fn graph(splits: usize, reads: Vec<ReadRange>, scan: Box<dyn Operator>, sinks: Vec<Box<dyn Operator>>) -> Graph {
    let split = |rank| Split { item: rank as u32, blocks: vec![0], reads: reads.clone(), decoded_bytes: 100 };
    let mut stages = vec![Stage { name: "scan", op_class: "Scan", instances: vec![scan], keyed: false }];
    if !sinks.is_empty() {
        stages.push(Stage { name: "sink", op_class: "Sink", instances: sinks, keyed: true });
    }
    Graph {
        splits: (0..splits).map(split).collect(),
        stages,
        closes: Default::default(),
        state: vec![],
        fixed_bytes: 0,
        outputs: vec![],
        cache: Cache::alone(Store::new(4)),
        remote: None,
    }
}

/// What a payload goes back to, as its ticket should have it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cause {
    Split(Rank),
    /// An advance that a stage was told.
    Advance(usize, Rank),
}

/// What is known about a run at any moment, from outside the runtime.
#[derive(Default)]
pub struct Ledger {
    /// Payloads that were sent and whose handler has not returned.
    under_way: HashMap<u64, Cause>,
    /// The blocks that the scan has not handled, by their split and their place in it.
    blocks: BTreeSet<(Rank, usize)>,
    /// Per stage and instance the last mark whose handler has returned.
    advanced: Vec<Vec<Option<Rank>>>,
    sent: u64,
    pub commits: usize,
    /// When the fault of the job happened.
    pub failed: Option<Instant>,
    /// Whether the instance in which it happened was called once more.
    pub called_again: bool,
}

pub fn lock(ledger: &Mutex<Ledger>) -> MutexGuard<'_, Ledger> {
    ledger.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Ledger {
    /// Whether it was right to tell `stage` of `mark`.
    fn check_advance(&self, stage: usize, mark: Rank) -> Result<()> {
        let wrong = |what: String| Err(Error::internal(format!("stage {stage} was told {mark} too early: {what}")));
        if let Some((rank, index)) = self.blocks.first().filter(|(rank, _)| *rank < mark) {
            return wrong(format!("block {index} of split {rank} is not handled"));
        }
        let is_before = |cause: &Cause| match *cause {
            Cause::Split(rank) => rank < mark,
            Cause::Advance(of, told) => of < stage && told <= mark,
        };
        if let Some(cause) = self.under_way.values().find(|cause| is_before(cause)) {
            return wrong(format!("a payload of {cause:?} is under way"));
        }
        if stage > 0 && self.advanced[stage - 1].iter().any(|passed| *passed < Some(mark)) {
            return wrong(format!("the stage before is at {:?}", self.advanced[stage - 1]));
        }
        Ok(())
    }
}

/// One instance of any stage.
struct Node {
    job: Arc<Job>,
    ledger: Arc<Mutex<Ledger>>,
    /// Per output and group: when it opens and closes.
    spans: Arc<[BTreeMap<u32, (Rank, Rank)>]>,
    stage: usize,
    number: usize,
    passed: Option<Rank>,
    calls: usize,
    /// Per output and group: values that wait for their group to close, or in a sink for the end.
    held: Vec<BTreeMap<u32, Vec<u64>>>,
}

impl Node {
    fn random(&self, n: u64) -> u64 {
        mix(&[self.job.seed, self.stage as u64, self.number as u64, self.calls as u64, n])
    }

    /// Takes a random time, so that frames overtake each other in as many ways as possible.
    fn wait(&self) {
        let random = self.random(0);
        match random % 4 {
            0 => {}
            1 => std::thread::yield_now(),
            2 => (0..random % 2000).for_each(|_| std::hint::spin_loop()),
            _ if self.job.delay_us == 0 => {}
            _ => std::thread::sleep(Duration::from_micros((random >> 33) % self.job.delay_us)),
        }
    }

    fn maybe_fail(&mut self) -> Result<()> {
        self.calls += 1;
        let Some(Fault { stage, instance, after, how }) = self.job.fault else { return Ok(()) };
        if (stage, instance) == (self.stage, self.number) && self.calls - 1 > after {
            lock(&self.ledger).called_again = true;
        }
        if (stage, instance, after) != (self.stage, self.number, self.calls - 1) {
            return Ok(());
        }
        lock(&self.ledger).failed = Some(Instant::now());
        match how {
            How::Error => Err(Error::data("a bad tile")),
            How::Panic => panic!("a fault"),
        }
    }

    fn is_sink(&self) -> bool {
        self.stage == self.job.sink()
    }

    /// Keeps the values or sends them on.
    fn take(
        &mut self,
        output: usize,
        group: u32,
        values: Vec<u64>,
        lease: Lease,
        cause: Cause,
        out: &dyn Out,
    ) -> Result<()> {
        if !self.is_sink() && self.job.outputs[output].visits[self.stage] != Visit::Hold {
            return self.send(output, group, values, lease, cause, out);
        }
        // A sink gets what an advance has caused after the group has closed.
        if !self.is_sink() && Some(self.spans[output][&group].1) <= self.passed {
            return Err(Error::internal(format!("{values:?} came after group {group} had closed")));
        }
        self.held[output].entry(group).or_default().extend(values);
        Ok(())
    }

    fn send(
        &mut self,
        output: usize,
        group: u32,
        values: Vec<u64>,
        lease: Lease,
        cause: Cause,
        out: &dyn Out,
    ) -> Result<()> {
        let visits = &self.job.outputs[output].visits;
        let next = (self.stage + 1..visits.len()).find(|stage| visits[*stage] != Visit::Skip);
        let stage = next.unwrap_or(self.job.sink());
        // In one payload or two; the lease goes with the first.
        let cut = self.random(values.first().copied().unwrap_or(1)) as usize % (values.len() + 1);
        let (first, second) = values.split_at(cut);
        for (values, lease) in [(first, Some(lease)), (second, None)] {
            if values.is_empty() && lease.is_none() {
                continue;
            }
            let id = {
                let mut ledger = lock(&self.ledger);
                ledger.sent += 1;
                let id = ledger.sent;
                ledger.under_way.insert(id, cause);
                id
            };
            let to = match stage {
                stage if stage == self.job.sink() => To::Instance { stage, instance: output },
                stage if self.job.middle[stage - 1].0 => {
                    To::Instance { stage, instance: self.random(id) as usize % self.job.instances(stage) }
                }
                stage => To::Any { stage },
            };
            let columns = vec![u64::values(vec![id]), u64::values(values.to_vec())];
            let state =
                State { group, place: Place::Whole, columns, keys: None, lease: lease.unwrap_or(Lease::none()) };
            out.send(to, output, Payload::State(state))?;
        }
        Ok(())
    }
}

impl Operator for Node {
    fn on_data(&mut self, output: usize, payload: Payload, out: &dyn Out) -> Result<()> {
        self.maybe_fail()?;
        self.wait();
        match payload {
            Payload::Block(FetchedBlock { split, index, bytes }) => {
                server::check(&split.reads[split.reads_of(index)], &bytes)?;
                let rank = split.item as Rank;
                if Some(rank) < self.passed {
                    return Err(Error::internal(format!("split {rank} came after {:?}", self.passed)));
                }
                for output in 0..self.job.outputs.len() {
                    let group = self.job.group(output, rank as usize);
                    let values = self.job.values(output, rank as usize);
                    let values = values.into_iter().skip(index).step_by(split.blocks.len()).collect();
                    self.take(output, group, values, Lease::none(), Cause::Split(rank), out)?;
                }
                if !lock(&self.ledger).blocks.remove(&(rank, index)) {
                    return Err(Error::internal(format!("block {index} of split {rank} came twice")));
                }
            }
            Payload::State(State { group, columns, lease, .. }) => {
                let id = u64::slice(&columns[0]).unwrap()[0];
                let values = u64::slice(&columns[1]).unwrap().to_vec();
                let cause = lock(&self.ledger).under_way.get(&id).copied();
                let cause = cause.ok_or_else(|| Error::internal(format!("payload {id} came twice")))?;
                let is_late = match cause {
                    Cause::Split(rank) => Some(rank) < self.passed,
                    Cause::Advance(_, mark) => Some(mark) <= self.passed,
                };
                if is_late {
                    return Err(Error::internal(format!("a payload of {cause:?} came after {:?}", self.passed)));
                }
                self.take(output, group, values, lease, cause, out)?;
                lock(&self.ledger).under_way.remove(&id);
            }
            other => return Err(Error::internal(format!("nobody sent {other:?}"))),
        }
        Ok(())
    }

    fn on_advance(&mut self, mark: Rank, out: &dyn Out) -> Result<()> {
        lock(&self.ledger).check_advance(self.stage, mark)?;
        if Some(mark) <= self.passed {
            return Err(Error::internal(format!("told {mark} after {:?}", self.passed)));
        }
        self.maybe_fail()?;
        self.wait();
        let passed = self.passed.replace(mark).unwrap_or(0);
        for output in 0..self.job.outputs.len() {
            if self.is_sink() || self.job.outputs[output].visits[self.stage] != Visit::Hold {
                continue;
            }
            let spans = self.spans.clone();
            for (group, _) in spans[output].iter().filter(|(_, span)| (passed + 1..=mark).contains(&span.1)) {
                let lease = out.lease(self.job.outputs[output].share);
                let values = self.held[output].remove(group).unwrap_or_default();
                // Of a group of which nothing came here, only some instances send on that they have nothing.
                if !values.is_empty() || self.random(*group as u64).is_multiple_of(2) {
                    self.send(output, *group, values, lease, Cause::Advance(self.stage, mark), out)?;
                }
            }
        }
        if self.is_sink() && mark == self.job.splits as Rank {
            let rows =
                || self.held[self.number].iter().flat_map(|(group, values)| values.iter().map(|v| (*group as u64, *v)));
            let (groups, values): (Vec<_>, Vec<_>) = rows().unzip();
            let columns = [("group", UInt64Array::from(groups)), ("value", UInt64Array::from(values))];
            let columns = columns.map(|(name, column)| (name, Arc::new(column) as _));
            out.publish(self.number, RecordBatch::try_from_iter(columns)?);
            lock(&self.ledger).commits += 1;
        }
        lock(&self.ledger).advanced[self.stage][self.number] = Some(mark);
        Ok(())
    }
}
