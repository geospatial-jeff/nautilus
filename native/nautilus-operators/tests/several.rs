//! The operators of a run on several processes, one call at a time: where a keeper sends a group that closes, when a
//! merger finishes one, and what the encode stage does where the sinks are and where they are not.

mod common;

use std::cell::{Cell, RefCell};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use arrow::array::{ArrayRef, AsArray, Int64Array, RecordBatch};
use arrow::compute::concat_batches;
use arrow::datatypes::Int64Type;
use common::{Away, Keep, Memory, Random, closes};
use nautilus_core::physical::{
    Aggregate, Function, HeldBy, KeyLayout, MergerSpec, OutputColumns, PhysicalOutput, Place, ReductionSpec, Route,
    Share,
};
use nautilus_core::plan::Expr;
use nautilus_core::{
    Account, Axis, BlockGrid, Column, Encoded, ErrorKind, FetchedBlock, Finished, Lease, Native, Out, Payload, Rank,
    Result, ResultData, ResultPart, Sink, Source, Split, Stage, To, ValueType, Wanted,
};
use nautilus_operators::{Collect, MERGE};

/// The number of the encode stage in a run on several processes, and of the sink stage where there is one.
const ENCODE: usize = MERGE + 1;
const SINK: usize = ENCODE + 1;

/// Twelve rows in six items of one split each, and an output with one row per group of items: its rows and the sum
/// of their values, which are the numbers of the rows.
struct Rows {
    source: Memory,
    splits: Vec<Split>,
    spec: Arc<ReductionSpec>,
}

impl Rows {
    fn new(group_of_item: [u32; 6]) -> Rows {
        let items = Axis { starts: (0..=6).map(|item| item * 2).collect() };
        let grid = BlockGrid { axes: vec![items], item_axis: Some(0) };
        let values = f32::values((0..12).map(|row| row as f32).collect::<Vec<_>>());
        let source = Memory::new(grid.clone(), 6, vec![("value", Column::dense(values, 1))], Random(1));
        let splits = source.outline(&Wanted::default()).unwrap();
        let groups = 1 + group_of_item.into_iter().max().unwrap();
        let numbers: ArrayRef = Arc::new(Int64Array::from_iter_values(0..groups as i64));
        let fold = |name: &str, function, column, result| Aggregate { name: name.into(), function, column, result };
        let spec = ReductionSpec {
            group_of_item: group_of_item.into(),
            group_keys: vec![("group".into(), numbers)],
            groups,
            columns: vec![ValueType::Float32, ValueType::Int64],
            missing: vec![false, false],
            keys: vec![],
            aggregates: vec![
                fold("rows", Function::Count, None, ValueType::Int64),
                fold("sum", Function::Sum, Some(0), ValueType::Float64),
            ],
            grid: Arc::new(grid),
        };
        Rows { source, splits, spec: Arc::new(spec) }
    }

    /// The bytes that the reader pays for one copy of the state of a group.
    fn bytes(&self) -> u64 {
        nautilus_reduce::state_bytes(&self.spec, Place::Whole).unwrap()
    }

    /// The stages of a process that has these splits, in this order, or why they cannot be built.
    fn try_stages(&self, splits: &[Split], sink: Box<dyn Sink>, share: Option<&Share>) -> Result<Vec<Stage>> {
        let held = HeldBy::Scan { closes: closes(splits, &self.spec.group_of_item, self.spec.groups, |_| true) };
        let value = Expr::column("value");
        let columns = OutputColumns { filter: None, columns: vec![value.clone(), value.cast(ValueType::Int64)] };
        let output = PhysicalOutput { name: "sums".into(), columns, reduction: self.spec.clone(), held, sink };
        let source: Arc<dyn Source> = Arc::new(self.source.clone());
        let wanted = Wanted { columns: ["value"].map(String::from).into() };
        let spill = nautilus_store::spill(None, None).unwrap();
        nautilus_operators::stages(&source, &wanted, vec![output], 1, splits.len(), share, &spill)
    }

    fn stages(&self, splits: &[Split], sink: Box<dyn Sink>, share: Option<&Share>) -> Vec<Stage> {
        self.try_stages(splits, sink, share).unwrap()
    }

    /// The stages of process 0 if it has these splits, and one merger that waits for this many parts of each group.
    fn home(&self, splits: &[Split], sink: &Keep, parts: &[u32]) -> Vec<Stage> {
        let share = share_of(0, vec![Route::Here; parts.len()], vec![parts.to_vec()]);
        self.stages(splits, Box::new(sink.clone()), Some(&share))
    }

    /// What the state stage of process `process` sends to the merger of process 0, to which all its groups go. It has
    /// the splits of `items`, and reads only the first `read` of them: a group of the others closes with nothing in it.
    fn parts(&self, process: usize, items: [usize; 3], read: usize) -> Vec<Payload> {
        let splits = items.map(|item| self.splits[item].clone());
        let home = Route::Merger { process: 0, instance: 0 };
        let share = share_of(process, vec![home; self.spec.groups as usize], vec![]);
        let mut stages = self.stages(&splits, Box::new(Keep::default().elsewhere()), Some(&share));
        let out = through_state(&mut stages, &splits[..read], 3);
        assert!(out.sent.take().is_empty(), "every group goes to another process");
        let part = |away: Away| {
            assert_eq!((away.process, away.to, away.output), (0, To::Instance { stage: MERGE, instance: 0 }, 0));
            away.payload
        };
        out.away.take().into_iter().map(part).collect()
    }

    /// The result of every group as a run on one process gives it that reads the first `read` splits, in the order of
    /// the groups.
    fn alone(&self, read: usize) -> Vec<RecordBatch> {
        let mut stages = self.stages(&self.splits, Box::new(Keep::default()), None);
        let out = through_state(&mut stages, &self.splits[..read], 6);
        tables(out.sent.take(), 2)
    }
}

fn share_of(process: usize, routes: Vec<Route>, mergers: Vec<Vec<u32>>) -> Share {
    share_in(Place::Whole, process, routes, mergers)
}

/// The share of a process of three whose one keeper sends each group as `routes` say, and whose mergers wait for
/// these parts.
fn share_in(place: Place, process: usize, routes: Vec<Route>, mergers: Vec<Vec<u32>>) -> Share {
    let merger = |parts: Vec<u32>| MergerSpec { output: 0, place, parts: parts.into() };
    let mergers = mergers.into_iter().map(merger).collect();
    Share { process, processes: 3, routes: vec![vec![routes.into()]], mergers, gathers: false }
}

#[derive(Default)]
struct Returned(AtomicU64);
impl Account for Returned {
    fn give_back(&self, bytes: u64) {
        self.0.fetch_add(bytes, Relaxed);
    }
}

/// Keeps what the calls of a test send and publish, and counts what they lease and what comes back.
#[derive(Default)]
struct Calls {
    sent: RefCell<Vec<(To, usize, Payload)>>,
    away: RefCell<Vec<Away>>,
    published: RefCell<Vec<RecordBatch>>,
    leased: Cell<u64>,
    returned: Arc<Returned>,
}

impl Calls {
    fn returned(&self) -> u64 {
        self.returned.0.load(Relaxed)
    }
}

impl Out for Calls {
    fn send(&self, to: To, output: usize, payload: Payload) -> Result<()> {
        self.sent.borrow_mut().push((to, output, payload));
        Ok(())
    }
    fn send_away(&self, process: usize, to: To, output: usize, payload: Payload, lease: Lease) -> Result<()> {
        self.away.borrow_mut().push(Away { process, to, output, payload, lease });
        Ok(())
    }
    fn owe(&self, bytes: u64) -> Lease {
        self.lease(bytes)
    }
    fn lease(&self, bytes: u64) -> Lease {
        self.leased.set(self.leased.get() + bytes);
        Lease::new(bytes, self.returned.clone())
    }
    fn publish(&self, _: usize, table: RecordBatch) {
        self.published.borrow_mut().push(table);
    }
}

/// Runs splits through the one instance of the scan, tells the scan and then the state stage the mark `end`, and
/// returns what the state stage sent.
fn through_state(stages: &mut [Stage], splits: &[Split], end: Rank) -> Calls {
    let out = Calls::default();
    for split in splits {
        let split = Arc::new(split.clone());
        for index in 0..split.blocks.len() {
            let fetched = FetchedBlock { split: split.clone(), index, bytes: vec![] };
            stages[0].instances[0].on_data(0, Payload::Block(fetched), &out).unwrap();
        }
    }
    stages[0].instances[0].on_advance(end, &out).unwrap();
    for (to, output, payload) in out.sent.take() {
        let To::Instance { stage: 1, instance } = to else { panic!("the scan sent to {to:?}") };
        stages[1].instances[instance].on_data(output, payload, &out).unwrap();
    }
    stages[1].instances.iter_mut().for_each(|keeper| keeper.on_advance(end, &out).unwrap());
    out
}

/// The group of a result with one row.
fn group_of(table: &RecordBatch) -> i64 {
    table.column(0).as_primitive::<Int64Type>().value(0)
}

/// The tables of results that were sent to the encode stage, which has the number `encode`, in the order of their
/// groups.
fn tables(sent: Vec<(To, usize, Payload)>, encode: usize) -> Vec<RecordBatch> {
    let table = |(to, output, payload): (To, usize, Payload)| {
        assert_eq!((to, output), (To::Any { stage: encode }, 0));
        let Payload::Result(Finished::Part(ResultPart { data: ResultData::Table(table), .. })) = payload else {
            panic!("the result of a group is a table here")
        };
        table
    };
    let mut tables: Vec<_> = sent.into_iter().map(table).collect();
    tables.sort_by_key(group_of);
    tables
}

/// One keeper and six groups that close at one mark, three with rows and three without: of each kind one that this
/// process finishes, one whose merger is here, and one whose merger is in another process.
#[test]
fn a_keeper_sends_each_group_that_closes_where_its_route_says() {
    let rows = Rows::new([0, 1, 2, 3, 4, 5]);
    let (here, near) = (Route::Here, Route::Merger { process: 1, instance: 0 });
    let far = Route::Merger { process: 2, instance: 3 };
    let share = share_of(1, vec![here, near, far, here, near, far], vec![vec![0, 2, 0, 0, 2, 0]]);
    let mut stages = rows.stages(&rows.splits, Box::new(Keep::default().elsewhere()), Some(&share));
    // The splits of the groups 3 to 5 are not read, so these close with nothing in them.
    let out = through_state(&mut stages, &rows.splits[..3], 6);
    let (bytes, merger) = (rows.bytes(), To::Instance { stage: MERGE, instance: 0 });

    let sent = out.sent.take();
    let [
        (to, 0, Payload::Result(Finished::Part(result))),
        (near_state, 0, Payload::State(state)),
        (near_none, 0, none),
    ] = &sent[..]
    else {
        panic!("a result, and a state and a word for the merger of this process: {sent:?}")
    };
    assert_eq!((*to, *near_state, *near_none), (To::Any { stage: ENCODE }, merger, merger));
    let ResultData::Table(table) = &result.data else { panic!("the result of a group is a table here") };
    assert_eq!((group_of(table), result.lease.bytes()), (0, bytes));
    // The lease goes with the state to a merger of the same process, which gives it back when it has merged.
    assert_eq!((state.group, state.lease.bytes()), (1, bytes));
    assert!(matches!(none, Payload::EndOfPart { group: 4, pieces: 0 }), "{none:?}");

    let away = out.away.take();
    let [state, none] = &away[..] else { panic!("a state and a word for the merger of process 2") };
    let merger = To::Instance { stage: MERGE, instance: 3 };
    assert_eq!((state.process, state.to, state.output), (2, merger, 0));
    assert_eq!((none.process, none.to, none.output), (2, merger, 0));
    // A lease gives back to the process that made it, so it stays here until the other process has the state.
    assert!(matches!(&state.payload, Payload::State(state) if state.group == 2 && state.lease.bytes() == 0));
    assert_eq!(state.lease.bytes(), bytes);
    assert!(matches!(none.payload, Payload::EndOfPart { group: 5, pieces: 0 }) && none.lease.bytes() == 0);

    // The scan and the keeper each lease their copy of all six groups, and what is not sent on is back at once.
    assert_eq!((out.leased.get(), out.returned()), (12 * bytes, 9 * bytes));
    drop((sent, away));
    assert_eq!(out.returned(), 12 * bytes);
}

/// Two processes each have one item of every group, and send their parts in any order.
#[test]
fn a_merger_finishes_a_group_when_its_last_part_has_arrived() {
    let rows = Rows::new([0, 0, 1, 1, 2, 2]);
    let expected = rows.alone(6);
    assert_eq!(expected.len(), 3);
    for seed in 0..40 {
        let mut parts = rows.parts(1, [0, 2, 4], 3);
        parts.extend(rows.parts(2, [1, 3, 5], 3));
        Random(seed).shuffle(&mut parts);
        let mut stages = rows.home(&[], &Keep::default(), &[2, 2, 2]);
        let out = Calls::default();
        let (mut arrived, mut finished) = ([0; 3], 0);
        for part in parts {
            let Payload::State(state) = &part else { panic!("both processes have rows of every group") };
            let group = state.group as usize;
            stages[MERGE].instances[0].on_data(0, part, &out).unwrap();
            arrived[group] += 1;
            finished += (arrived[group] == 2) as usize;
            assert_eq!(out.sent.borrow().len(), finished, "seed {seed}: a result with the second part, and only then");
        }
        // The last mark finds nothing to wait for.
        stages[MERGE].instances[0].on_advance(0, &out).unwrap();
        // What a merger holds was never paid for by a reader, so its results have no lease.
        let has_no_lease = |(_, _, payload): &(To, usize, Payload)| matches!(payload, Payload::Result(Finished::Part(result)) if result.lease.bytes() == 0);
        assert!(out.sent.borrow().iter().all(has_no_lease) && out.leased.get() == 0, "seed {seed}");
        assert_eq!(tables(out.sent.take(), ENCODE), expected, "seed {seed}");
    }
}

/// A process that has splits of a group and saw no row of it says so, and the merger counts that as its part.
#[test]
fn a_part_without_a_state_counts_and_adds_nothing() {
    let rows = Rows::new([0, 0, 1, 1, 2, 2]);
    // Group 2: its item 5 is not read, and then its item 4 is not read either.
    for (read, expected) in [(3, rows.alone(5)), (2, rows.alone(4))] {
        let mut parts = rows.parts(1, [0, 2, 4], read);
        parts.extend(rows.parts(2, [1, 3, 5], 2));
        let without = parts.iter().filter(|part| matches!(part, Payload::EndOfPart { group: 2, pieces: 0 })).count();
        assert_eq!(without, 4 - read);
        let mut stages = rows.home(&[], &Keep::default(), &[2, 2, 2]);
        let out = Calls::default();
        for part in parts {
            stages[MERGE].instances[0].on_data(0, part, &out).unwrap();
        }
        stages[MERGE].instances[0].on_advance(0, &out).unwrap();
        // A group of which no process saw a row has no result, as in a run on one process.
        assert_eq!(expected.len(), read);
        assert_eq!(tables(out.sent.take(), ENCODE), expected);
    }
}

#[test]
fn a_merger_that_lacks_a_part_at_the_last_mark_fails() {
    let rows = Rows::new([0, 0, 1, 1, 2, 2]);
    // Process 0 has two splits of its own, so its last mark is 2.
    let mut stages = rows.home(&rows.splits[..2], &Keep::default(), &[2, 2, 2]);
    let merger = &mut stages[MERGE].instances[0];
    let out = Calls::default();
    for part in rows.parts(1, [0, 2, 4], 3) {
        merger.on_data(0, part, &out).unwrap();
    }
    // An earlier mark says nothing about what the other processes have sent.
    merger.on_advance(1, &out).unwrap();
    let error = merger.on_advance(2, &out).unwrap_err();
    let message = "the merger of sums lacks 1 of the parts of group 0, and every process has sent its parts";
    assert_eq!((error.kind, &*error.message), (ErrorKind::Internal, message));
    assert!(out.sent.borrow().is_empty(), "no result is made of the parts that came");
}

/// A bucket comes in pieces, which the merger counts: it finishes the group neither before the last of them nor
/// without it, whatever comes first.
#[test]
fn a_bucket_is_finished_when_all_pieces_of_all_parts_have_arrived() {
    let mut rows = Rows::new([0; 6]);
    // Every row has a value of its own.
    let key = KeyLayout::Hashed { column: 1, value_type: ValueType::Int64, buckets: 1, most: 12 };
    Arc::get_mut(&mut rows.spec).unwrap().keys = vec![("key".into(), key)];
    let share = share_in(Place::Bucket(0), 0, vec![Route::Here], vec![vec![2]]);
    let home = || rows.stages(&[], Box::new(Keep::default()), Some(&share));
    // What the scans of two processes have sent, each in a piece of its own for each of its splits.
    let parts = || {
        let pieces = rows.splits.iter().flat_map(|split| {
            let route = Route::Merger { process: 0, instance: 0 };
            let share = share_of(1, vec![route], vec![]);
            let mut stages =
                rows.stages(std::slice::from_ref(split), Box::new(Keep::default().elsewhere()), Some(&share));
            let sent = through_state(&mut stages, std::slice::from_ref(split), 1).away.take();
            assert!(matches!(sent[1].payload, Payload::EndOfPart { group: 0, pieces: 1 }), "{sent:?}");
            sent.into_iter().map(|away| away.payload).take(1)
        });
        pieces.chain([2, 4].map(|pieces| Payload::EndOfPart { group: 0, pieces })).collect::<Vec<_>>()
    };
    for seed in 0..50 {
        let (mut stages, out, mut parts) = (home(), Calls::default(), parts());
        Random(seed).shuffle(&mut parts);
        while let Some(part) = parts.pop() {
            assert!(out.sent.borrow().is_empty(), "seed {seed}: a result before the last piece");
            stages[MERGE].instances[0].on_data(0, part, &out).unwrap();
        }
        stages[MERGE].instances[0].on_advance(0, &out).unwrap();
        assert_eq!(tables(out.sent.take(), ENCODE)[0].num_rows(), 12, "seed {seed}");
    }

    let (mut stages, out) = (home(), Calls::default());
    for part in parts().into_iter().skip(1) {
        stages[MERGE].instances[0].on_data(0, part, &out).unwrap();
    }
    let error = stages[MERGE].instances[0].on_advance(0, &out).unwrap_err();
    assert_eq!(error.message, "the merger of sums, bucket 0 lacks 1 pieces of group 0");
    assert!(out.sent.borrow().is_empty(), "no result is made of the pieces that came");
}

#[test]
fn a_part_that_a_merger_does_not_wait_for_fails() {
    let rows = Rows::new([0, 0, 1, 1, 2, 2]);
    // The home of the groups 0 and 2, which have one part each.
    let mut stages = rows.home(&[], &Keep::default(), &[1, 0, 1]);
    let merger = &mut stages[MERGE].instances[0];
    let out = Calls::default();
    let mut parts = rows.parts(1, [0, 2, 4], 3).into_iter();
    let again = rows.parts(2, [1, 3, 5], 3).swap_remove(0);
    merger.on_data(0, parts.next().unwrap(), &out).unwrap();
    assert_eq!(out.sent.borrow().len(), 1);

    let encoded = Payload::Encoded(Encoded::Table(rows.alone(6).swap_remove(0)));
    let refused = [
        // A second part of group 0, which is finished.
        (again, "the merger of sums got a part of group 0, of which it waits for none"),
        // A part of group 1, whose home is elsewhere.
        (parts.next().unwrap(), "the merger of sums got a part of group 1, of which it waits for none"),
        // A group that the output does not have.
        (
            Payload::EndOfPart { group: 3, pieces: 0 },
            "the merger of sums got a part of group 3, of which it waits for none",
        ),
        (encoded, "the merge stage got a payload of another stage"),
    ];
    for (part, message) in refused {
        let error = merger.on_data(0, part, &out).unwrap_err();
        assert_eq!((error.kind, &*error.message), (ErrorKind::Internal, message));
    }
    assert_eq!(out.sent.borrow().len(), 1, "a refused part changes nothing");
}

/// The one process of a run, and the process of several that has the sinks.
#[test]
fn where_the_sinks_are_a_result_goes_from_the_encoder_to_the_sink_of_its_output() {
    let rows = Rows::new([0, 1, 2, 3, 4, 5]);
    for share in [None, Some(share_of(0, vec![Route::Here; 6], vec![]))] {
        let sink = Keep::default();
        let mut stages = rows.stages(&rows.splits, Box::new(sink.clone()), share.as_ref());
        let encode = stages.len() - 2;
        assert_eq!(encode, if share.is_some() { ENCODE } else { 2 });
        let out = through_state(&mut stages, &rows.splits, 6);
        for (to, output, payload) in out.sent.take() {
            assert_eq!(to, To::Any { stage: encode });
            stages[encode].instances[0].on_data(output, payload, &out).unwrap();
        }
        let to_sink = |(to, output, payload): &(To, usize, Payload)| {
            let is_written = matches!(payload, Payload::Encoded(Encoded::Written { .. }));
            (*to, *output) == (To::Instance { stage: encode + 1, instance: 0 }, 0) && is_written
        };
        assert!(out.sent.borrow().len() == 6 && out.sent.borrow().iter().all(to_sink), "{:?}", out.sent);
        assert!(out.away.borrow().is_empty());
        assert_eq!(sink.kept.lock().unwrap().parts.len(), 6);
        // The encoder of a process that has the sink is done with the cells, and with what was paid for them.
        assert_eq!(out.returned(), out.leased.get());
    }
}

#[test]
fn a_process_without_sinks_sends_what_it_encodes_to_the_process_that_has_them() {
    let rows = Rows::new([0, 1, 2, 3, 4, 5]);
    let sink = Keep::default();
    let share = |process| share_of(process, vec![Route::Here; 6], vec![]);
    let mut stages = rows.stages(&rows.splits, Box::new(sink.elsewhere()), Some(&share(1)));
    assert_eq!(stages.len(), ENCODE + 1);
    let out = through_state(&mut stages, &rows.splits, 6);
    for (to, output, payload) in out.sent.take() {
        assert_eq!(to, To::Any { stage: ENCODE });
        stages[ENCODE].instances[0].on_data(output, payload, &out).unwrap();
    }
    assert!(out.sent.borrow().is_empty(), "this process has no stage after the encoders");
    let encoded = out.away.take();
    assert_eq!(encoded.len(), 6);
    // What the keeper leased is not back: the encoded bytes are in this process until process 0 has taken them in.
    assert_eq!((out.leased.get(), out.returned()), (12 * rows.bytes(), 6 * rows.bytes()));
    assert!(sink.kept.lock().unwrap().parts.is_empty(), "the process of the sink stores the parts");

    let mut stages = rows.stages(&[], Box::new(sink.clone()), Some(&share(0)));
    let at_home = Calls::default();
    for away in encoded {
        // To the encode stage and not to the sink: storing is work that any thread there can do.
        assert_eq!((away.process, away.to, away.output), (0, To::Any { stage: ENCODE }, 0));
        assert!(matches!(away.payload, Payload::Encoded(Encoded::Files { .. })), "{:?}", away.payload);
        assert_eq!(away.lease.bytes(), rows.bytes());
        stages[ENCODE].instances[0].on_data(away.output, away.payload, &at_home).unwrap();
    }
    assert_eq!(out.returned(), out.leased.get());
    let to_sink = |(to, output, payload): &(To, usize, Payload)| {
        let is_written = matches!(payload, Payload::Encoded(Encoded::Written { .. }));
        (*to, *output) == (To::Instance { stage: SINK, instance: 0 }, 0) && is_written
    };
    assert!(at_home.sent.borrow().len() == 6 && at_home.sent.borrow().iter().all(to_sink), "{:?}", at_home.sent);
    assert_eq!(sink.kept.lock().unwrap().parts.len(), 6);

    // A process without sinks stores nothing, and no output has the number 1.
    let files = || Payload::Encoded(Encoded::Files { name: String::new(), files: vec![], cells: 0 });
    let mut stages = rows.stages(&rows.splits, Box::new(sink.elsewhere()), Some(&share(1)));
    let encoder = &mut stages[ENCODE].instances[0];
    assert_eq!(encoder.on_data(0, files(), &out).unwrap_err().kind, ErrorKind::Internal);
    assert_eq!(encoder.on_data(1, files(), &out).unwrap_err().kind, ErrorKind::Internal);
}

/// The rows of `collect` are not compressed, so they cross as they are, and the sink returns them all.
#[test]
fn the_rows_for_collect_cross_as_they_are() {
    let rows = Rows::new([0, 1, 2, 3, 4, 5]);
    let share = |process| share_of(process, vec![Route::Here; 6], vec![]);
    let collect = || Collect::new(rows.spec.table_schema().unwrap());
    let mut stages = rows.stages(&rows.splits, Box::new(collect()), Some(&share(1)));
    let out = through_state(&mut stages, &rows.splits, 6);
    for (_, output, payload) in out.sent.take() {
        stages[ENCODE].instances[0].on_data(output, payload, &out).unwrap();
    }
    let mut collect = collect();
    collect.open().unwrap();
    let mut stages = rows.stages(&[], Box::new(collect), Some(&share(0)));
    let at_home = Calls::default();
    let mut sent = vec![];
    for away in out.away.take() {
        let Payload::Encoded(Encoded::Table(table)) = &away.payload else { panic!("{:?} is no table", away.payload) };
        sent.push(table.clone());
        stages[ENCODE].instances[0].on_data(away.output, away.payload, &at_home).unwrap();
    }
    for (to, output, payload) in at_home.sent.take() {
        assert_eq!(to, To::Instance { stage: SINK, instance: 0 });
        stages[SINK].instances[0].on_data(output, payload, &at_home).unwrap();
    }
    // Process 0 has no split, so its last mark is 0.
    stages[SINK].instances[0].on_advance(0, &at_home).unwrap();
    let expected = concat_batches(&sent[0].schema(), &sent).unwrap();
    assert_eq!((expected.num_rows(), at_home.published.take()), (6, vec![expected]));
}

#[test]
fn the_stages_of_a_process_follow_from_its_share() {
    let rows = Rows::new([0, 0, 1, 1, 2, 2]);
    let shape = |stages: &[Stage]| -> Vec<(&'static str, &'static str, bool, usize)> {
        stages.iter().map(|stage| (stage.name, stage.op_class, stage.keyed, stage.instances.len())).collect()
    };
    let (scan, state) = (("scan", "Scan", false, 1), ("state", "Keeper", true, 1));
    let (encode, sink) = (("encode", "Encode", false, 1), ("sink", "Write", true, 1));

    let alone = rows.stages(&rows.splits, Box::new(Keep::default()), None);
    assert_eq!(shape(&alone), [scan, state, encode, sink]);
    let caller = rows.home(&rows.splits, &Keep::default(), &[2, 2, 2]);
    assert_eq!(shape(&caller), [scan, state, ("merge", "Merger", true, 1), encode, sink]);
    // The sink of a process that has none panics when it is opened or asked for the encoder of its own process.
    let share = share_of(1, vec![Route::Merger { process: 0, instance: 0 }; 3], vec![]);
    let worker = rows.stages(&rows.splits, Box::new(Keep::default().elsewhere()), Some(&share));
    assert_eq!(shape(&worker), [scan, state, ("merge", "Merger", true, 0), encode]);
    assert_eq!(caller[MERGE].name, "merge");
}

#[test]
fn a_share_that_does_not_fit_the_outputs_is_refused() {
    let rows = Rows::new([0, 0, 1, 1, 2, 2]);
    let here = || vec![Route::Here; 3];
    let fits = || share_of(0, here(), vec![vec![2, 0, 2]]);
    assert!(rows.try_stages(&rows.splits, Box::new(Keep::default()), Some(&fits())).is_ok());
    // A share that fits but for its one merger, and one whose first group goes to the first merger of a process.
    let merger = |output, place, groups: usize| {
        let merger = MergerSpec { output, place, parts: vec![2; groups].into() };
        Share { mergers: vec![merger], ..fits() }
    };
    let to =
        |process, mergers| share_of(0, vec![Route::Merger { process, instance: 0 }, Route::Here, Route::Here], mergers);
    let wrong = [
        ("a process that the run does not have", Share { process: 3, ..fits() }),
        ("routes for no output", Share { routes: vec![], ..fits() }),
        ("routes for two places of an output that has one", Share { routes: vec![vec![here().into(); 2]], ..fits() }),
        ("routes for two of three groups", share_of(0, vec![Route::Here; 2], vec![])),
        ("a route to a merger that this process does not have", to(0, vec![])),
        ("a route to a merger that does not wait for the group", to(0, vec![vec![0, 2, 2]])),
        ("a route to a process that the run does not have", to(3, vec![])),
        ("a merger of an output that is not there", merger(1, Place::Whole, 3)),
        ("a merger of a block for state that the scan holds", merger(0, Place::Block(0), 3)),
        ("a merger with parts of four groups", merger(0, Place::Whole, 4)),
    ];
    for (what, share) in wrong {
        let Err(error) = rows.try_stages(&rows.splits, Box::new(Keep::default()), Some(&share)) else {
            panic!("{what} was taken")
        };
        assert_eq!(error.kind, ErrorKind::Internal, "{what}");
        assert!(error.message.starts_with("the share of the plan does not fit its outputs"), "{what}: {error}");
    }
}
