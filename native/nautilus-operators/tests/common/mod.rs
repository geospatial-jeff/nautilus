//! A dataset in memory, and a run on one thread that takes every step in a random order that the runtime allows: of
//! one process, or of several that send each other the parts of their groups.

#![allow(dead_code)] // each test file compiles this module for itself

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use arrow::array::RecordBatch;
use nautilus_core::physical::{HeldBy, MergerSpec, NEVER, PhysicalOutput, Place, Route, Share, StateCost};
use nautilus_core::telemetry::{EventLog, InstanceRecorder, RunRecorder, Tier};
use nautilus_core::{
    Account, Axis, BlockGrid, Chunk, Column, DatasetSchema, Decoder, Encoded, Encoder, FetchedBlock, Lease, Out,
    Payload, Rank, Result, ResultData, ResultPart, SchemaColumn, Shape, Sink, Source, Split, Stage, To, Values, Varies,
    Wanted,
};

/// Numbers that look random and are the same for the same seed.
#[derive(Clone)]
pub struct Random(pub u64);

impl Random {
    /// A number below `end`, which must not be 0.
    pub fn below(&mut self, end: usize) -> usize {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as usize % end
    }
    pub fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }
    pub fn shuffle<T>(&mut self, all: &mut [T]) {
        (1..all.len()).for_each(|at| all.swap(at, self.below(at + 1)));
    }
    /// The borders of blocks that together have `cells` cells.
    pub fn axis(&mut self, cells: usize) -> Axis {
        let mut starts = vec![0, cells as u64];
        (0..self.below(4)).for_each(|_| starts.push(self.below(cells) as u64));
        starts.sort_unstable();
        starts.dedup();
        Axis { starts }
    }
}

/// Columns with one value per cell. The cells of the first item come first, or, if the items follow each other along
/// a dimension, those of the window in row-major order.
#[derive(Clone)]
pub struct Memory {
    pub schema: DatasetSchema,
    pub grid: BlockGrid,
    pub columns: Vec<Column<'static>>,
    /// For the sizes of the chunks.
    pub random: Random,
}

impl std::fmt::Debug for Memory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Memory({:?})", self.grid)
    }
}

impl Memory {
    pub fn new(grid: BlockGrid, items: usize, columns: Vec<(&str, Column<'static>)>, random: Random) -> Memory {
        let all: Vec<_> = (0..grid.axes.len()).collect();
        let column = |(name, column): &(&str, Column<'static>)| SchemaColumn {
            name: name.to_string(),
            data_type: column.values.value_type().arrow(),
            varies: Varies::Cells(all.clone()),
            values: None,
            range: None,
            missing: column.valid.is_some(),
        };
        let columns_of = columns.iter().map(column).collect();
        let schema =
            DatasetSchema { dimensions: all.iter().map(|d| format!("d{d}")).collect(), items, columns: columns_of };
        Memory { schema, grid, columns: columns.into_iter().map(|(_, column)| column).collect(), random }
    }

    /// The place of a cell of a block in the columns.
    pub fn index(&self, item: u32, block: u32, place: &Shape) -> usize {
        let (origin, window) = (self.grid.origin(item, block), self.grid.window());
        let item = if self.grid.item_axis.is_some() { 0 } else { item as usize };
        let axes = window.iter().zip(origin).zip(place.iter());
        axes.fold(item, |all, ((cells, first), at)| all * *cells as usize + first as usize + *at as usize)
    }
}

impl Source for Memory {
    fn schema(&self) -> &DatasetSchema {
        &self.schema
    }
    fn grid(&self) -> &BlockGrid {
        &self.grid
    }
    fn outline(&self, _: &Wanted) -> Result<Vec<Split>> {
        let split = |item, block| Split { item, blocks: vec![block], reads: vec![], decoded_bytes: 0 };
        let blocks = self.grid.blocks();
        Ok((0..self.schema.items as u32).flat_map(|item| (0..blocks).map(move |block| split(item, block))).collect())
    }
    /// Nothing is read, so the splits are the parts.
    fn splits(&self, _: &Wanted, parts: &[Split]) -> Result<Vec<Split>> {
        Ok(parts.to_vec())
    }
    /// The columns are always all columns.
    fn decoder(&self, wanted: &Wanted) -> Result<Box<dyn Decoder>> {
        assert!(wanted.columns.iter().eq(self.schema.columns.iter().map(|column| &column.name)));
        Ok(Box::new(self.clone()))
    }
    fn decoder_bytes(&self, _: &Wanted) -> u64 {
        0
    }
}

impl Decoder for Memory {
    /// Cuts the block along its first dimension into chunks of random size.
    fn decode(
        &mut self,
        split: &Split,
        index: usize,
        _: &[bytes::Bytes],
        each: &mut dyn FnMut(&Chunk<'_>) -> Result<()>,
    ) -> Result<()> {
        let block = split.blocks[index];
        let of_block = self.grid.shape(split.item, block);
        let mut offset = Shape::zeros(of_block.len());
        while offset[0] < of_block[0] {
            let mut shape = of_block;
            shape[0] = 1 + self.random.below((of_block[0] - offset[0]) as usize) as u32;
            let cells: Vec<_> =
                (0..shape.cells()).map(|at| self.index(split.item, block, &shape.place(at).plus(&offset))).collect();
            let column = |column: &Column<'static>| {
                let mut values = Values::with_capacity(column.values.value_type(), cells.len());
                cells.iter().for_each(|&at| values.extend(&column.values.slice(at..at + 1)));
                let valid = column.valid.as_ref().map(|valid| cells.iter().map(|&at| valid[at]).collect::<Vec<_>>());
                // As a source does that finds nothing missing in a chunk.
                let valid = valid.filter(|valid| valid.contains(&0)).map(Into::into);
                Column { values, valid, repeat: Shape::ones(shape.len()) }
            };
            let columns = self.columns.iter().map(column).collect();
            each(&Chunk { item: split.item, block, offset, shape, selected: None, columns })?;
            offset[0] += shape[0];
        }
        Ok(())
    }
}

/// What reached a sink.
#[derive(Debug, Default)]
pub struct Kept {
    pub parts: Vec<ResultData>,
    pub added: usize,
    pub committed: bool,
    /// What processes without the sink have encoded and its process has not stored, under the name that crosses. A
    /// real encoder sends compressed bytes. Here the cells wait in the memory that the processes of a test share.
    crossing: BTreeMap<String, ResultData>,
    /// How many parts processes without the sink have encoded.
    encoded_elsewhere: u64,
}

/// A sink that keeps the parts as the state stage and the mergers made them.
#[derive(Clone, Debug, Default)]
pub struct Keep {
    pub kept: Arc<Mutex<Kept>>,
    /// Whether this is what a process without the sink has of it. That gives encoders and nothing else.
    elsewhere: bool,
}

impl Keep {
    /// This sink as a process without sinks has it.
    pub fn elsewhere(&self) -> Keep {
        Keep { kept: self.kept.clone(), elsewhere: true }
    }
}

impl Sink for Keep {
    fn open(&mut self) -> Result<()> {
        assert!(!self.elsewhere, "a process without the sink opens it");
        Ok(())
    }
    fn encoder(&self) -> Result<Box<dyn Encoder>> {
        assert!(!self.elsewhere, "a process without the sink asks for the encoder of the sink's process");
        Ok(Box::new(self.clone()))
    }
    fn encoder_elsewhere(&self) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(Elsewhere(self.kept.clone())))
    }
    fn encoder_bytes(&self) -> u64 {
        0
    }
    fn add(&mut self, part: Encoded) -> Result<()> {
        assert!(!self.elsewhere, "a process without the sink adds to it");
        assert!(!matches!(part, Encoded::Files { .. }), "a part of another process reached the sink and is not stored");
        let mut kept = self.kept.lock().unwrap();
        assert!(!kept.committed);
        kept.added += 1;
        Ok(())
    }
    fn commit(&mut self) -> Result<Option<RecordBatch>> {
        assert!(!self.elsewhere, "a process without the sink commits it");
        let mut kept = self.kept.lock().unwrap();
        assert!(!kept.committed && kept.added >= kept.parts.len(), "committed twice or before the last part");
        kept.committed = true;
        Ok(None)
    }
}

/// The encoder of the sink's process.
impl Encoder for Keep {
    fn encode(&mut self, part: ResultPart) -> Result<Encoded> {
        self.kept.lock().unwrap().parts.push(part.data);
        Ok(Encoded::Written { name: String::new(), bytes: 0, cells: 0 })
    }
    fn store(&mut self, part: Encoded) -> Result<Encoded> {
        let Encoded::Files { name, .. } = part else { panic!("only what an encoder elsewhere made is stored") };
        let mut kept = self.kept.lock().unwrap();
        let data = kept.crossing.remove(&name).expect("a part is stored once");
        kept.parts.push(data);
        Ok(Encoded::Written { name: String::new(), bytes: 0, cells: 0 })
    }
}

/// The encoder of a process without the sink, see [`Kept::crossing`].
struct Elsewhere(Arc<Mutex<Kept>>);

impl Encoder for Elsewhere {
    fn encode(&mut self, part: ResultPart) -> Result<Encoded> {
        // An encoder drops the lease when it is done with the cells, and that is too early here.
        assert_eq!(part.lease.bytes(), 0, "the lease of a part must last until the sink's process has the part");
        let cells = match &part.data {
            ResultData::Table(table) => table.num_rows(),
            ResultData::Block { shape, .. } => shape.cells(),
            ResultData::Tables(_) => panic!("an encoder gets tables that are made"),
        };
        let mut kept = self.0.lock().unwrap();
        kept.encoded_elsewhere += 1;
        let name = kept.encoded_elsewhere.to_string();
        kept.crossing.insert(name.clone(), part.data);
        Ok(Encoded::Files { name, files: vec![], cells: cells as u64 })
    }
}

/// What the reader of one process has paid for state, what was taken over, and what came back.
#[derive(Default)]
struct Ledger {
    paid: u64,
    owed: AtomicU64,
    taken: AtomicU64,
    returned: Arc<Returned>,
}
#[derive(Default)]
struct Returned(AtomicU64);
impl Account for Returned {
    fn give_back(&self, bytes: u64) {
        self.0.fetch_add(bytes, Relaxed);
    }
}

/// A payload that a call sends to another process, as [`Out::send_away`] gets it.
#[derive(Debug)]
pub struct Away {
    pub process: usize,
    pub to: To,
    pub output: usize,
    pub payload: Payload,
    pub lease: Lease,
}

/// The run's side of one call. It keeps what the call sends, and the run passes it on when the call has returned.
struct Call<'a> {
    sent: RefCell<Vec<(To, usize, Payload)>>,
    away: RefCell<Vec<Away>>,
    ledger: &'a Ledger,
    tables: &'a RefCell<Vec<RecordBatch>>,
    recorder: Option<&'a InstanceRecorder>,
}
impl Out for Call<'_> {
    fn send(&self, to: To, output: usize, payload: Payload) -> Result<()> {
        self.sent.borrow_mut().push((to, output, payload));
        Ok(())
    }
    fn send_away(&self, process: usize, to: To, output: usize, payload: Payload, lease: Lease) -> Result<()> {
        self.away.borrow_mut().push(Away { process, to, output, payload, lease });
        Ok(())
    }
    fn owe(&self, bytes: u64) -> Lease {
        // As if it had been paid for, so that the sums of the ledger still tell whether all of it comes back.
        self.ledger.owed.fetch_add(bytes, Relaxed);
        self.lease(bytes)
    }
    fn lease(&self, bytes: u64) -> Lease {
        self.ledger.taken.fetch_add(bytes, Relaxed);
        Lease::new(bytes, self.ledger.returned.clone())
    }
    fn publish(&self, _: usize, table: RecordBatch) {
        self.tables.borrow_mut().push(table);
    }
    fn recorder(&self) -> Option<&InstanceRecorder> {
        self.recorder
    }
}

/// What a frame was caused by. A cause is open as long as a frame of it waits.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Cause {
    /// A split of a process, by its rank there.
    Split(usize, Rank),
    /// That a stage of a process was told a mark.
    Advance(usize, usize, Rank),
    /// A payload that another process sent to this process. The number tells them apart.
    Remote(usize, u64),
}

impl Cause {
    fn is_remote(self) -> bool {
        matches!(self, Cause::Remote(..))
    }
}

enum Work {
    Data(usize, Payload),
    Advance(Rank),
}

/// Something that waits for an instance of a process, or for any of its stage.
struct Frame {
    process: usize,
    stage: usize,
    instance: Option<usize>,
    work: Work,
    cause: Cause,
}

enum Step {
    /// The reader of this process admits its next split.
    Admit(usize),
    Handle,
    /// A stage of a process is told a mark.
    Tell(usize, usize, Rank),
}

/// One process of a run.
pub struct Process {
    pub stages: Vec<Stage>,
    /// Its splits, in rank order.
    pub splits: Vec<Split>,
    /// The ranks at which a group closes here.
    pub closes: BTreeSet<Rank>,
    /// What its reader pays for state.
    pub state: Vec<StateCost>,
    /// `None` if it records nothing.
    pub recorded: Option<Recorded>,
}

/// The recorders of one process, and the log that has their events.
pub struct Recorded {
    pub run: RunRecorder,
    pub log: Arc<EventLog>,
}

/// How far one process is.
struct Side {
    ledger: Ledger,
    /// The rank of the split that its reader admits next.
    next: Rank,
    /// The number of its splits, which is its last mark.
    end: Rank,
    /// The marks that its stages are told.
    marks: BTreeSet<Rank>,
    /// Per stage the last mark it was told.
    told: Vec<Option<Rank>>,
    /// How many splits beyond the first unfinished one its reader admits.
    ahead: Rank,
}

impl Side {
    fn new(process: &Process, random: &mut Random) -> Side {
        let end = process.splits.len() as Rank;
        Side {
            ledger: Ledger::default(),
            next: 0,
            end,
            marks: process.closes.iter().copied().chain([end]).collect(),
            told: vec![None; process.stages.len()],
            ahead: 1 + random.below(12) as Rank,
        }
    }
}

/// The lowest rank of a process's splits that is not finished.
fn first_open(open: &BTreeMap<Cause, usize>, process: usize) -> Option<Rank> {
    open.keys().find_map(|cause| match cause {
        Cause::Split(of, rank) if *of == process => Some(*rank),
        _ => None,
    })
}

/// Whether a stage is done with the last mark it was told, and so is everything that it sent because of it.
fn is_done(open: &BTreeMap<Cause, usize>, side: &Side, process: usize, stage: usize) -> bool {
    side.told[stage].is_none_or(|mark| !open.contains_key(&Cause::Advance(process, stage, mark)))
}

/// Whether the other processes let a stage of `process` be told its last mark, by the rule of the runtime: the stage
/// that receives their parts waits until each has sent all its parts, and the stages after it until nothing of the
/// others is under way and, where the sinks are, until each has sent everything.
fn others_allow(
    gathers: Option<usize>,
    sides: &[Side],
    open: &BTreeMap<Cause, usize>,
    frames: &[Frame],
    process: usize,
    stage: usize,
) -> bool {
    let Some(gathers) = gathers.filter(|gathers| stage >= *gathers) else { return true };
    let is_over = |other: usize, stage: usize| {
        let side = &sides[other];
        side.told[stage] == Some(side.end) && is_done(open, side, other, stage)
    };
    let mut others = (0..sides.len()).filter(|other| *other != process);
    if stage == gathers {
        // In the runtime a part lies in the inbox of its merger before the word that all parts are sent, and the
        // merger handles its inbox in order. Here frames are handled in any order, so the mark waits for the parts.
        let is_part = |frame: &Frame| (frame.process, frame.stage) == (process, stage) && frame.cause.is_remote();
        return others.all(|other| is_over(other, gathers - 1)) && !frames.iter().any(is_part);
    }
    let under_way = open.keys().any(|cause| matches!(cause, Cause::Remote(to, _) if *to == process));
    !under_way && (process != 0 || others.all(|other| is_over(other, sides[other].told.len() - 1)))
}

/// The stage that a payload goes to, and the instance if it names one.
fn target(to: To) -> (usize, Option<usize>) {
    match to {
        To::Instance { stage, instance } => (stage, Some(instance)),
        To::Any { stage } => (stage, None),
    }
}

/// Runs the splits of every process through its stages. Process 0 has the sinks. Always one of the steps that the
/// contract of [`nautilus_core::operator`] allows next is taken, whichever `random` says: a split is admitted, any
/// payload that waits is handled by any instance it may go to, or a stage is told of a mark, not always the first it
/// could be told. What one process sends to another waits there like every other payload, and what the sender paid
/// for it comes back when the receiver is done with it.
///
/// Checks for every process that what is given back for state was paid before, and that in the end everything is.
/// Returns the tables that sinks published.
pub fn run(processes: &mut [Process], random: &mut Random) -> Vec<RecordBatch> {
    let tables = RefCell::default();
    // The stage that receives the parts of other processes.
    let gathers = processes[0].stages.iter().position(|stage| stage.name == "merge");
    assert!(gathers.is_some() || processes.len() == 1, "several processes need the merge stage");
    let mut sides: Vec<Side> = processes.iter().map(|process| Side::new(process, random)).collect();
    let (mut frames, mut open) = (Vec::<Frame>::new(), BTreeMap::<Cause, usize>::new());
    // What a process paid for a payload that it sent away, until the receiver is done with the payload.
    let mut held = BTreeMap::<Cause, (usize, Lease)>::new();
    let mut sent_away = 0;
    loop {
        let mut steps: Vec<_> = frames.iter().map(|_| Step::Handle).collect();
        for (process, side) in sides.iter().enumerate() {
            let first_open = first_open(&open, process);
            if side.next < side.end && side.next < first_open.unwrap_or(side.next) + side.ahead {
                steps.push(Step::Admit(process));
            }
            for stage in 0..side.told.len() {
                // One mark at a time, and only what the stage before is done with.
                if !is_done(&open, side, process, stage) {
                    continue;
                }
                let ready = |mark: &Rank| match stage {
                    0 => *mark <= side.next && first_open.is_none_or(|rank| rank >= *mark),
                    _ => side.told[stage - 1] >= Some(*mark) && is_done(&open, side, process, stage - 1),
                };
                // The other processes hold back only the last mark.
                let allowed =
                    |mark: &Rank| *mark < side.end || others_allow(gathers, &sides, &open, &frames, process, stage);
                let marks = side.marks.iter().copied().filter(|mark| Some(*mark) > side.told[stage]);
                steps.extend(marks.filter(ready).filter(allowed).map(|mark| Step::Tell(process, stage, mark)));
            }
        }
        if steps.is_empty() {
            break;
        }
        match steps.swap_remove(random.below(steps.len())) {
            Step::Admit(process) => {
                let (of, side) = (&processes[process], &mut sides[process]);
                let costs: Vec<_> = of.state.iter().filter(|cost| cost.opens == side.next).collect();
                side.ledger.paid += costs.iter().map(|cost| cost.bytes).sum::<u64>();
                // The reader counts a group as open when it pays for the group's state.
                if let Some(recorded) = &of.recorded {
                    recorded.run.groups_open.add(costs.len() as u64);
                }
                let split = Arc::new(of.splits[side.next as usize].clone());
                let cause = Cause::Split(process, side.next);
                let blocks = split.blocks.len();
                for index in 0..blocks {
                    let fetched = FetchedBlock { split: split.clone(), index, bytes: vec![] };
                    let work = Work::Data(0, Payload::Block(fetched));
                    frames.push(Frame { process, stage: 0, instance: None, work, cause });
                }
                open.insert(cause, blocks);
                side.next += 1;
            }
            Step::Tell(process, stage, mark) => {
                sides[process].told[stage] = Some(mark);
                let cause = Cause::Advance(process, stage, mark);
                let instances = processes[process].stages[stage].instances.len();
                for instance in 0..instances {
                    frames.push(Frame { process, stage, instance: Some(instance), work: Work::Advance(mark), cause });
                }
                // A merge stage may have no instance, and is then done with the mark at once.
                if instances > 0 {
                    open.insert(cause, instances);
                }
            }
            Step::Handle => {
                let Frame { process, stage, instance, work, cause } = frames.swap_remove(random.below(frames.len()));
                let Process { stages, recorded, .. } = &mut processes[process];
                let instance = instance.unwrap_or_else(|| random.below(stages[stage].instances.len()));
                let recorder = recorded.as_ref().map(|recorded| &recorded.run.stages[stage].instances[instance]);
                let (sent, away) = (RefCell::default(), RefCell::default());
                let out = Call { sent, away, ledger: &sides[process].ledger, tables: &tables, recorder };
                let operator = &mut stages[stage].instances[instance];
                match work {
                    Work::Data(output, payload) => operator.on_data(output, payload, &out).unwrap(),
                    Work::Advance(mark) => operator.on_advance(mark, &out).unwrap(),
                }
                let (sent, away) = (out.sent.into_inner(), out.away.into_inner());
                for (to, output, payload) in sent {
                    let (to, instance) = target(to);
                    assert!(to > stage && stages[to].keyed == instance.is_some(), "stage {stage} sent to {to}");
                    frames.push(Frame { process, stage: to, instance, work: Work::Data(output, payload), cause });
                    *open.get_mut(&cause).unwrap() += 1;
                }
                for Away { process: other, to, output, payload, lease } in away {
                    let (to, instance) = target(to);
                    let fits = processes.get(other).and_then(|other| other.stages.get(to));
                    let fits = fits.is_some_and(|stage| stage.keyed == instance.is_some());
                    assert!(
                        gathers.is_some() && other != process && to >= stage && fits,
                        "stage {stage} of process {process} sent to stage {to} of process {other}"
                    );
                    match &payload {
                        Payload::State(state) => assert_eq!(state.lease.bytes(), 0, "a state crossed with its lease"),
                        Payload::EndOfPart { .. } | Payload::Encoded(Encoded::Files { .. } | Encoded::Table(_)) => {}
                        other => panic!("{other:?} cannot cross to another process"),
                    }
                    sent_away += 1;
                    let cause = Cause::Remote(other, sent_away);
                    let work = Work::Data(output, payload);
                    frames.push(Frame { process: other, stage: to, instance, work, cause });
                    open.insert(cause, 1);
                    held.insert(cause, (process, lease));
                }
                let left = open.get_mut(&cause).unwrap();
                *left -= 1;
                if *left == 0 {
                    open.remove(&cause);
                    match cause {
                        // The receiver is done with the payload, so the sender gets back what it paid for it.
                        Cause::Remote(..) => drop(held.remove(&cause)),
                        Cause::Advance(of, stage, mark) if stage + 1 == processes[of].stages.len() => {
                            let closed = processes[of].state.iter().filter(|cost| cost.closes <= mark);
                            let due: u64 = closed.map(|cost| cost.bytes).sum();
                            // What another process has not taken in yet is rightly not back.
                            let away = held.values().filter(|(sender, _)| *sender == of);
                            let away: u64 = away.map(|(_, lease)| lease.bytes()).sum();
                            let back = sides[of].ledger.returned.0.load(Relaxed);
                            assert!(back + away >= due, "the state of a finished group is not free");
                        }
                        _ => {}
                    }
                }
            }
        }
        for side in &sides {
            let paid = side.ledger.paid + side.ledger.owed.load(Relaxed);
            assert!(side.ledger.returned.0.load(Relaxed) <= paid, "more came back than was paid");
        }
    }
    assert!(frames.is_empty() && held.is_empty(), "the run hangs");
    for (process, side) in processes.iter().zip(sides) {
        assert!(side.next == side.end && side.told.iter().all(|mark| *mark == Some(side.end)), "the run hangs");
        let Ledger { paid, owed, taken, returned } = side.ledger;
        let paid = paid + owed.into_inner();
        assert_eq!((paid, paid), (taken.into_inner(), returned.0.load(Relaxed)), "paid, taken over and given back");
        if let Some(recorded) = &process.recorded {
            assert_eq!(recorded.run.groups_open.value(), 0, "a group that the reader counted as open has not closed");
        }
    }
    tables.into_inner()
}

/// The closing rank of each group, for the splits that `counts` accepts.
pub fn closes(splits: &[Split], group_of_item: &[u32], groups: u32, counts: impl Fn(&Split) -> bool) -> Arc<[Rank]> {
    let mut closes = vec![NEVER; groups as usize];
    for (rank, split) in splits.iter().enumerate().filter(|(_, split)| counts(split)) {
        closes[group_of_item[split.item as usize] as usize] = rank as Rank + 1;
    }
    closes.into()
}

/// Every place where groups of an output close, with the closing ranks there, in the order of the state stage.
fn places(output: &PhysicalOutput) -> Vec<(Place, &Arc<[Rank]>)> {
    match &output.held {
        HeldBy::Scan { closes } => output.reduction.kept_at().into_iter().map(|place| (place, closes)).collect(),
        HeldBy::Owners { closes } => (0..).map(Place::Block).zip(closes).collect(),
    }
}

/// The share of every process, from the outputs as each process has them: the same outputs, with the closing ranks
/// of its own splits.
///
/// A group that closes in one process is finished there. One that closes in several has its home in the process at
/// `(group + place) % n` of those `n`, counted in rising order, where `place` counts the places of the output. The
/// mergers of a process are in the order of the outputs and, within one, of the places.
pub fn shares(outputs: &[&[PhysicalOutput]]) -> Vec<Share> {
    let processes = outputs.len();
    let share = |process| Share { process, processes, routes: vec![], mergers: vec![], gathers: true };
    let mut shares: Vec<Share> = (0..processes).map(share).collect();
    for (number, output) in outputs[0].iter().enumerate() {
        let groups = output.reduction.groups as usize;
        let of_process: Vec<_> = outputs.iter().map(|outputs| places(&outputs[number])).collect();
        let mut routes = vec![vec![]; processes];
        for (index, (place, _)) in of_process[0].iter().enumerate() {
            let closes = |process: usize, group: usize| of_process[process][index].1[group] != NEVER;
            // Per group its home and the number of its parts, if it closes in several processes.
            let home = |group: usize| {
                let all: Vec<usize> = (0..processes).filter(|process| closes(*process, group)).collect();
                (all.len() > 1).then(|| (all[(group + index) % all.len()], all.len() as u32))
            };
            let homes: Vec<Option<(usize, u32)>> = (0..groups).map(home).collect();
            let mut instance_of = vec![None; processes];
            for (process, share) in shares.iter_mut().enumerate() {
                let parts = |home: &Option<(usize, u32)>| match home {
                    Some((at, parts)) if *at == process => *parts,
                    _ => 0,
                };
                let parts: Vec<u32> = homes.iter().map(parts).collect();
                if parts.iter().any(|parts| *parts > 0) {
                    instance_of[process] = Some(share.mergers.len() as u32);
                    share.mergers.push(MergerSpec { output: number, place: *place, parts: parts.into() });
                }
            }
            for (process, routes) in routes.iter_mut().enumerate() {
                let route = |group: usize| match homes[group] {
                    Some((home, _)) if closes(process, group) => {
                        Route::Merger { process: home as u32, instance: instance_of[home].unwrap() }
                    }
                    _ => Route::Here,
                };
                routes.push((0..groups).map(route).collect::<Arc<[Route]>>());
            }
        }
        shares.iter_mut().zip(routes).for_each(|(share, routes)| share.routes.push(routes));
    }
    shares
}

/// What one process of a run gets.
pub struct Part {
    /// Its splits, in rank order.
    pub splits: Vec<Split>,
    /// The outputs with the closing ranks of these splits. A process other than the first has sinks that only give
    /// encoders ([`Keep::elsewhere`]).
    pub outputs: Vec<PhysicalOutput>,
    /// Instances of its scan.
    pub instances: usize,
}

/// Builds the stages of every process. One part is a run on one process; of several, the first has the sinks, which
/// are opened here. `records` says whether the instances record what they do.
pub fn processes(source: &Memory, parts: Vec<Part>, records: bool) -> Vec<Process> {
    let wanted = Wanted { columns: source.schema.columns.iter().map(|column| column.name.clone()).collect() };
    let source: Arc<dyn Source> = Arc::new(source.clone());
    let outputs: Vec<&[PhysicalOutput]> = parts.iter().map(|part| &part.outputs[..]).collect();
    let shares: Vec<Option<Share>> =
        if parts.len() > 1 { shares(&outputs).into_iter().map(Some).collect() } else { vec![None] };
    let build = |(number, (mut part, share)): (usize, (Part, Option<Share>))| {
        let routes = share.as_ref().map(|share| &share.routes[..]);
        let state = nautilus_operators::state_costs(&part.outputs, &part.splits, part.instances, routes).unwrap();
        let closes = nautilus_operators::closing_ranks(&part.outputs);
        // A group whose home is here closes once more, in its merger.
        let merged = |output: usize| {
            let mergers = share.iter().flat_map(|share| &share.mergers).filter(|merger| merger.output == output);
            mergers.map(|merger| merger.parts.iter().filter(|parts| **parts > 0).count() as u64).sum::<u64>()
        };
        let groups = part.outputs.iter().enumerate();
        let groups: Vec<u64> = groups.map(|(at, output)| nautilus_operators::groups(output) + merged(at)).collect();
        if number == 0 {
            part.outputs.iter_mut().for_each(|output| output.sink.open().unwrap());
        }
        let splits = part.splits.len();
        let spill = nautilus_store::spill(None, None).unwrap();
        let stages =
            nautilus_operators::stages(&source, &wanted, part.outputs, part.instances, splits, share.as_ref(), &spill);
        let stages = stages.unwrap();
        let recorded = records.then(|| {
            let log = Arc::new(EventLog::new(Tier::CountersPlusEvents, 1 << 16));
            let of_stages = stages.iter().map(|stage| (stage.name, stage.op_class, stage.instances.len()));
            Recorded { run: RunRecorder::new(of_stages, splits as u64, groups, log.clone()), log }
        });
        Process { stages, splits: part.splits, closes, state, recorded }
    };
    parts.into_iter().zip(shares).enumerate().map(build).collect()
}

/// Builds the stages of every process, runs them, and returns what each sink got.
pub fn results(source: &Memory, parts: Vec<Part>, sinks: &[Keep], random: &mut Random) -> Vec<Kept> {
    run(&mut processes(source, parts, false), random);
    let taken = sinks.iter().map(|sink| std::mem::take(&mut *sink.kept.lock().unwrap()));
    taken.inspect(|kept| assert!(kept.committed && kept.crossing.is_empty(), "a part did not reach its sink")).collect()
}
