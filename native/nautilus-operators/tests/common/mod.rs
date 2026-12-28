//! A dataset in memory, and a run on one thread that takes every step in a random order that the runtime allows.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use arrow::array::RecordBatch;
use nautilus_core::physical::{NEVER, PhysicalOutput, StateCost};
use nautilus_core::{
    Account, Axis, BlockGrid, Chunk, Column, DatasetSchema, Decoder, Encoded, Encoder, FetchedSplit, Lease, Out,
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
    fn splits(&self, _: &Wanted) -> Result<Vec<Split>> {
        let split = |item, block| Split { item, blocks: vec![block], reads: vec![], decoded_bytes: 0 };
        let blocks = self.grid.blocks();
        Ok((0..self.schema.items as u32).flat_map(|item| (0..blocks).map(move |block| split(item, block))).collect())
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
    /// Cuts a block along its first dimension into chunks of random size.
    fn decode(
        &mut self,
        split: &Split,
        _: &[bytes::Bytes],
        each: &mut dyn FnMut(&Chunk<'_>) -> Result<()>,
    ) -> Result<()> {
        for &block in &split.blocks {
            let of_block = self.grid.shape(split.item, block);
            let mut offset = Shape::zeros(of_block.len());
            while offset[0] < of_block[0] {
                let mut shape = of_block;
                shape[0] = 1 + self.random.below((of_block[0] - offset[0]) as usize) as u32;
                let cells: Vec<_> = (0..shape.cells())
                    .map(|at| self.index(split.item, block, &shape.place(at).plus(&offset)))
                    .collect();
                let column = |column: &Column<'static>| {
                    let mut values = Values::with_capacity(column.values.value_type(), cells.len());
                    cells.iter().for_each(|&at| values.extend(&column.values.slice(at..at + 1)));
                    let valid =
                        column.valid.as_ref().map(|valid| cells.iter().map(|&at| valid[at]).collect::<Vec<_>>());
                    // As a source does that finds nothing missing in a chunk.
                    let valid = valid.filter(|valid| valid.contains(&0)).map(Into::into);
                    Column { values, valid, repeat: Shape::ones(shape.len()) }
                };
                let columns = self.columns.iter().map(column).collect();
                each(&Chunk { item: split.item, block, offset, shape, selected: None, columns })?;
                offset[0] += shape[0];
            }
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
}

/// A sink that keeps the parts as the owners and mergers sent them.
#[derive(Clone, Debug, Default)]
pub struct Keep(pub Arc<Mutex<Kept>>);

impl Sink for Keep {
    fn open(&mut self) -> Result<()> {
        Ok(())
    }
    fn encoder(&self) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(self.clone()))
    }
    fn encoder_bytes(&self) -> u64 {
        0
    }
    fn add(&mut self, _: Encoded) -> Result<()> {
        let mut kept = self.0.lock().unwrap();
        assert!(!kept.committed);
        kept.added += 1;
        Ok(())
    }
    fn commit(&mut self) -> Result<Option<RecordBatch>> {
        let mut kept = self.0.lock().unwrap();
        assert!(!kept.committed && kept.added >= kept.parts.len(), "committed twice or before the last part");
        kept.committed = true;
        Ok(None)
    }
}

impl Encoder for Keep {
    fn encode(&mut self, part: ResultPart) -> Result<Encoded> {
        self.0.lock().unwrap().parts.push(part.data);
        Ok(Encoded::Written { name: String::new(), bytes: 0, cells: 0 })
    }
}

/// What the reader has paid for state, what was taken over, and what came back.
#[derive(Default)]
struct Ledger {
    paid: u64,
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

/// Records what one call sends.
struct Recorder<'a> {
    sent: RefCell<Vec<(To, usize, Payload)>>,
    ledger: &'a Ledger,
    tables: &'a RefCell<Vec<RecordBatch>>,
}
impl Out for Recorder<'_> {
    fn send(&self, to: To, output: usize, payload: Payload) -> Result<()> {
        self.sent.borrow_mut().push((to, output, payload));
        Ok(())
    }
    fn lease(&self, bytes: u64) -> Lease {
        self.ledger.taken.fetch_add(bytes, Relaxed);
        Lease::new(bytes, self.ledger.returned.clone())
    }
    fn publish(&self, _: usize, table: RecordBatch) {
        self.tables.borrow_mut().push(table);
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Cause {
    Split(Rank),
    Advance(usize, Rank),
}

enum Work {
    Data(usize, Payload),
    Advance(Rank),
}

/// Something that waits for an instance, or for any of its stage.
struct Frame {
    stage: usize,
    instance: Option<usize>,
    work: Work,
    cause: Cause,
}

enum Step {
    Admit,
    Handle,
    Tell(usize, Rank),
}

/// Runs the splits, which are in rank order, through the stages. Always one of the steps that the contract of
/// [`nautilus_core::operator`] allows next is taken, whichever `random` says: a split is admitted, any payload that
/// waits is handled by any instance it may go to, or a stage is told of a mark, not always the first it could be told.
///
/// Checks that what is given back for state was paid before, and that in the end everything is. Returns the tables
/// that sinks published.
pub fn run(
    stages: &mut [Stage],
    splits: &[Split],
    closes: &BTreeSet<Rank>,
    state: &[StateCost],
    random: &mut Random,
) -> Vec<RecordBatch> {
    let tables = RefCell::default();
    let end = splits.len() as Rank;
    let marks: BTreeSet<Rank> = closes.iter().copied().chain([end]).collect();
    let (mut ledger, mut next) = (Ledger::default(), 0);
    let (mut frames, mut open) = (Vec::<Frame>::new(), BTreeMap::<Cause, usize>::new());
    let mut told: Vec<Option<Rank>> = vec![None; stages.len()];
    let ahead = 1 + random.below(12) as Rank;
    loop {
        let unfinished = |mark: Rank| open.range(Cause::Split(0)..Cause::Split(mark)).next().is_some();
        let mut steps: Vec<_> = frames.iter().map(|_| Step::Handle).collect();
        let first_open = open.keys().find_map(|cause| if let Cause::Split(rank) = cause { Some(*rank) } else { None });
        if next < end && next < first_open.unwrap_or(next) + ahead {
            steps.push(Step::Admit);
        }
        for stage in 0..stages.len() {
            // One mark at a time, and only what the stage before is done with.
            let is_done =
                |stage: usize| told[stage].is_none_or(|mark| !open.contains_key(&Cause::Advance(stage, mark)));
            let ready = |mark: &Rank| match stage {
                0 => *mark <= next && !unfinished(*mark),
                _ => told[stage - 1] >= Some(*mark) && is_done(stage - 1),
            };
            if is_done(stage) {
                let ready = marks.iter().copied().filter(|mark| Some(*mark) > told[stage]).filter(ready);
                steps.extend(ready.map(|mark| Step::Tell(stage, mark)));
            }
        }
        if steps.is_empty() {
            break;
        }
        match steps.swap_remove(random.below(steps.len())) {
            Step::Admit => {
                ledger.paid += state.iter().filter(|cost| cost.opens == next).map(|cost| cost.bytes).sum::<u64>();
                let split = Arc::new(splits[next as usize].clone());
                let work = Work::Data(0, Payload::Split(FetchedSplit { split, bytes: vec![] }));
                frames.push(Frame { stage: 0, instance: None, work, cause: Cause::Split(next) });
                open.insert(Cause::Split(next), 1);
                next += 1;
            }
            Step::Tell(stage, mark) => {
                told[stage] = Some(mark);
                let cause = Cause::Advance(stage, mark);
                for instance in 0..stages[stage].instances.len() {
                    frames.push(Frame { stage, instance: Some(instance), work: Work::Advance(mark), cause });
                }
                open.insert(cause, stages[stage].instances.len());
            }
            Step::Handle => {
                let Frame { stage, instance, work, cause } = frames.swap_remove(random.below(frames.len()));
                let instance = instance.unwrap_or_else(|| random.below(stages[stage].instances.len()));
                let out = Recorder { sent: RefCell::default(), ledger: &ledger, tables: &tables };
                let operator = &mut stages[stage].instances[instance];
                match work {
                    Work::Data(output, payload) => operator.on_data(output, payload, &out).unwrap(),
                    Work::Advance(mark) => operator.on_advance(mark, &out).unwrap(),
                }
                for (to, output, payload) in out.sent.into_inner() {
                    let (to, instance) = match to {
                        To::Instance { stage, instance } => (stage, Some(instance)),
                        To::Any { stage } => (stage, None),
                    };
                    assert!(to > stage && stages[to].keyed == instance.is_some(), "stage {stage} sent to {to}");
                    frames.push(Frame { stage: to, instance, work: Work::Data(output, payload), cause });
                    *open.get_mut(&cause).unwrap() += 1;
                }
                let left = open.get_mut(&cause).unwrap();
                *left -= 1;
                if *left == 0 {
                    open.remove(&cause);
                    if let Cause::Advance(3, mark) = cause {
                        let due: u64 = state.iter().filter(|cost| cost.closes <= mark).map(|cost| cost.bytes).sum();
                        assert!(ledger.returned.0.load(Relaxed) >= due, "the state of a finished group is not free");
                    }
                }
            }
        }
        assert!(ledger.returned.0.load(Relaxed) <= ledger.paid, "more came back than was paid");
    }
    assert!(frames.is_empty() && next == end && told.iter().all(|mark| *mark == Some(end)), "the run hangs");
    assert_eq!((ledger.paid, ledger.paid), (ledger.taken.into_inner(), ledger.returned.0.load(Relaxed)));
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

/// Builds the stages of `outputs`, runs them, and returns what each sink got.
pub fn results(
    source: &Memory,
    splits: &[Split],
    outputs: Vec<(PhysicalOutput, Keep)>,
    instances: usize,
    random: &mut Random,
) -> Vec<Kept> {
    let (outputs, sinks): (Vec<_>, Vec<_>) = outputs.into_iter().unzip();
    let wanted = Wanted { columns: source.schema.columns.iter().map(|column| column.name.clone()).collect() };
    let state = nautilus_operators::state_costs(&outputs, splits, instances).unwrap();
    let closes = nautilus_operators::closing_ranks(&outputs);
    let source: Arc<dyn Source> = Arc::new(source.clone());
    let mut stages = nautilus_operators::stages(&source, &wanted, outputs, instances, splits.len()).unwrap();
    run(&mut stages, splits, &closes, &state, random);
    let taken = sinks.iter().map(|sink| std::mem::take(&mut *sink.0.lock().unwrap()));
    taken.inspect(|kept| assert!(kept.committed)).collect()
}
