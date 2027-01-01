//! Groups that close in the middle of the input, while splits after them are already under way.

mod common;

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use common::{Job, graph, jobs, mix, operator, run, server};
use nautilus_cache::Cache;
use nautilus_core::physical::Place;
use nautilus_core::telemetry::{Tier, Value};
use nautilus_core::{Error, ErrorKind, FetchedBlock, Lease, Native, Out, Payload, ReadRange, Split, Stage, State, To};
use nautilus_runtime::{Graph, Limits, RecorderRegistry};
use nautilus_store::Store;
use proptest::prelude::*;

/// Runs a job that must succeed. A run that hangs is cancelled, and that is an error.
fn check(job: &Job, memory: u64) {
    let ((graph, ledger), start) = (job.graph(), Instant::now());
    let limits = Limits { threads: job.threads, memory };
    let (tables, record) = run(graph, limits, &mut || start.elapsed() > Duration::from_secs(10));
    let tables = tables.unwrap_or_else(|error| panic!("{error}"));
    assert!(record.gauge("run", "memory.paid_bytes").unwrap().max <= memory);
    job.check(&tables, &record, &ledger);
}

proptest! {
    #![proptest_config(ProptestConfig { failure_persistence: None, max_shrink_time: 30_000, ..Default::default() })]

    /// The operators check that no payload comes twice or late and that no advance is early; `Job::check` that every
    /// value is in exactly one result, that of its group. With the smallest limit that is accepted the reader waits
    /// all the time, and must not wait for ever.
    #[test]
    fn every_value_is_in_exactly_one_result(job in jobs(), tight in any::<bool>()) {
        check(&job, if tight { job.smallest_limit() } else { 1 << 30 });
    }

    #[test]
    fn one_byte_less_than_the_smallest_limit_is_refused(job in jobs()) {
        prop_assume!(job.smallest_limit() > 0);
        let limits = Limits { threads: job.threads, memory: job.smallest_limit() - 1 };
        let error = run(job.graph().0, limits, &mut || false).0.unwrap_err();
        prop_assert_eq!(error.kind, ErrorKind::Memory);
        prop_assert!(error.message.contains("open state"), "{}", error);
    }
}

/// Frames so short that threads meet at the queues all the time: a frame that nobody is woken for shows here.
#[test]
fn a_burst_of_short_frames_loses_none() {
    const SPLITS: u64 = 20_000;
    let sum = Arc::new(AtomicU64::new(0));
    let state = |value: u64| {
        let columns = vec![u64::values(vec![value])];
        Payload::State(State { group: 0, place: Place::Whole, columns, keys: None, lease: Lease::none() })
    };
    let value_of = |payload: Payload| match payload {
        Payload::Block(block) => block.split.item as u64,
        Payload::State(state) => u64::slice(&state.columns[0]).unwrap()[0],
        other => panic!("nobody sent {other:?}"),
    };
    let nothing = |_, _: &dyn Out| Ok(());
    let scan = move |payload, out: &dyn Out| {
        let value = value_of(payload);
        out.send(To::Instance { stage: 1, instance: value as usize % 5 }, 0, state(value))
    };
    // Holds a sum until it is told to advance, and passes it on.
    let owner = || {
        let held = Arc::new(AtomicU64::new(0));
        let add = held.clone();
        let on_data = move |payload, _: &dyn Out| {
            add.fetch_add(value_of(payload), SeqCst);
            Ok(())
        };
        operator(on_data, move |_, out| out.send(To::Any { stage: 2 }, 0, state(held.swap(0, SeqCst))))
    };
    let pass =
        move |payload, out: &dyn Out| out.send(To::Instance { stage: 3, instance: 0 }, 0, state(value_of(payload)));
    let total = sum.clone();
    let sink = move |payload, _: &dyn Out| {
        total.fetch_add(value_of(payload), SeqCst);
        Ok(())
    };
    let split = |item| Split { item, blocks: vec![0], reads: vec![], decoded_bytes: 1 };
    let stage = |name, keyed, instances| Stage { name, op_class: "Calls", keyed, instances };
    let graph = Graph {
        splits: (0..SPLITS as u32).map(split).collect(),
        stages: vec![
            stage("scan", false, (0..12).map(|_| operator(scan, nothing)).collect()),
            stage("state", true, (0..5).map(|_| owner()).collect()),
            stage("encode", false, (0..12).map(|_| operator(pass, nothing)).collect()),
            stage("sink", true, vec![operator(sink, nothing)]),
        ],
        closes: (1..SPLITS).step_by(7).collect(),
        state: vec![],
        fixed_bytes: 0,
        outputs: vec![],
        cache: Cache::alone(Store::new(1)),
        remote: None,
    };
    let start = Instant::now();
    let limits = Limits { threads: 12, memory: 500 };
    let (result, record) = run(graph, limits, &mut || start.elapsed() > Duration::from_secs(60));
    result.unwrap();
    assert_eq!(sum.load(SeqCst), SPLITS * (SPLITS - 1) / 2);
    let received = ["scan", "state", "encode", "sink"].map(|stage| record.counter(stage, "operator.batches_in"));
    // Each instance is told every advance of its stage, and an owner sends one payload for each.
    let told = record.counter("state", "operator.on_advance_calls");
    assert_eq!(received, [SPLITS, SPLITS, told, told]);
    assert!(told >= 5 && told % 5 == 0, "{told}");
}

/// The blocks of a split reach the scan one by one. The split is finished when the last of them, and what each has
/// caused, is handled: only then may a group close that ends with it, and only then are its bytes given back.
#[test]
fn a_split_of_several_blocks_is_finished_once_and_after_the_last() {
    const SPLITS: usize = 12;
    const BLOCKS: usize = 3;
    /// The blocks that a stage has handled, by their split and their place in it.
    type Handled = Arc<Mutex<BTreeSet<(u64, usize)>>>;
    let all_before = |handled: &Handled, rank: u64| {
        let blocks = handled.lock().unwrap().range(..(rank, 0)).count();
        if blocks == rank as usize * BLOCKS {
            return Ok(());
        }
        Err(Error::internal(format!("only {blocks} blocks of the splits before {rank} are handled")))
    };
    let content: Arc<[u8]> = (0..2000u32).map(|at| (at % 251) as u8).collect();
    let file = Path::new(env!("CARGO_TARGET_TMPDIR")).join("blocks.bin");
    std::fs::write(&file, &content).unwrap();
    let file: Arc<str> = file.to_str().unwrap().into();

    // The bytes come from a file and from a server, and there is room for one split and for all.
    for (is_remote, is_tight) in [(false, false), (false, true), (true, false), (true, true)] {
        let split = |rank: usize| {
            let read = |part: usize| {
                let object = if is_remote { server::address(2000, rank, part as u64) } else { file.clone() };
                let start = 100 * (rank + part) as u64;
                ReadRange::part(object, start..start + 50)
            };
            let reads = (0..2 * BLOCKS).map(read).collect();
            Split { item: rank as u32, blocks: (0..BLOCKS as u32).collect(), reads, decoded_bytes: 100 }
        };
        let (scanned, folded) = (Handled::default(), Handled::default());
        let scan = || {
            let (handled, passed, content) = (scanned.clone(), scanned.clone(), content.clone());
            let on_data = move |payload, out: &dyn Out| {
                let Payload::Block(FetchedBlock { split, index, bytes }) = payload else { panic!("{payload:?}") };
                let (rank, reads) = (split.item as u64, &split.reads[split.reads_of(index)]);
                if is_remote {
                    server::check(reads, &bytes)?;
                } else {
                    let ranges = reads.iter().map(|read| read.range.clone().unwrap());
                    let expected = ranges.map(|range| &content[range.start as usize..range.end as usize]);
                    assert!(bytes.iter().map(|bytes| &bytes[..]).eq(expected), "other bytes than those of the file");
                }
                if is_tight {
                    all_before(&handled, rank)?;
                }
                std::thread::sleep(Duration::from_micros(mix(&[rank, index as u64]) % 3000));
                assert!(handled.lock().unwrap().insert((rank, index)), "block {index} of split {rank} came twice");
                let columns = vec![u64::values(vec![index as u64])];
                let state = State { group: split.item, place: Place::Whole, columns, keys: None, lease: Lease::none() };
                out.send(To::Instance { stage: 1, instance: 0 }, 0, Payload::State(state))
            };
            operator(on_data, move |mark, _| all_before(&passed, mark))
        };
        let last = Arc::new(AtomicU64::new(0));
        let owner = {
            let (handled, passed, last) = (folded.clone(), folded.clone(), last.clone());
            let on_data = move |payload, _: &dyn Out| {
                let Payload::State(state) = payload else { panic!("{payload:?}") };
                let index = u64::slice(&state.columns[0]).unwrap()[0];
                std::thread::sleep(Duration::from_micros(mix(&[index, state.group as u64]) % 1000));
                handled.lock().unwrap().insert((state.group as u64, index as usize));
                Ok(())
            };
            operator(on_data, move |mark, _| {
                last.store(mark, SeqCst);
                all_before(&passed, mark)
            })
        };
        let stage = |name, keyed, instances| Stage { name, op_class: "Calls", keyed, instances };
        let graph = Graph {
            splits: (0..SPLITS).map(split).collect(),
            stages: vec![stage("scan", false, (0..3).map(|_| scan()).collect()), stage("owner", true, vec![owner])],
            closes: (1..=SPLITS as u64).collect(),
            state: vec![],
            fixed_bytes: 0,
            outputs: vec![],
            cache: Cache::alone(Store::new(4)),
            remote: None,
        };
        let start = Instant::now();
        let limits = Limits { threads: 4, memory: if is_tight { split(0).cost() } else { 1 << 20 } };
        let (result, record) = run(graph, limits, &mut || start.elapsed() > Duration::from_secs(10));
        result.unwrap_or_else(|error| panic!("remote {is_remote}, tight {is_tight}: {error}"));
        assert_eq!(last.load(SeqCst), SPLITS as u64);
        let blocks = (SPLITS * BLOCKS) as u64;
        assert_eq!(["scan", "owner"].map(|stage| record.counter(stage, "operator.batches_in")), [blocks; 2]);
        assert_eq!(record.counter("run", "run.splits_done"), SPLITS as u64);
        let finished = record.events.iter().filter(|event| event.name == "split.finished");
        let mut finished: Vec<_> = finished.map(|event| event.fields[0].clone()).collect();
        finished.sort_by_key(|(_, rank)| match rank {
            Value::Number(rank) => *rank,
            other => panic!("{other:?}"),
        });
        assert_eq!(finished, (0..SPLITS as u64).map(|rank| ("split", Value::Number(rank))).collect::<Vec<_>>());
    }
}

/// Longer than the reader waits before it asks whether any bytes can still come back.
#[test]
fn the_reader_waits_for_a_slow_split() {
    let slow = |_, _: &dyn Out| {
        std::thread::sleep(Duration::from_millis(200));
        Ok(())
    };
    let graph = graph(3, vec![], operator(slow, |_, _| Ok(())), vec![]);
    let (result, record) = run(graph, Limits { threads: 2, memory: 100 }, &mut || false);
    result.unwrap();
    let waited = record.counter("run", "memory.wait_micros");
    assert!(waited > 300_000, "{waited}");
    assert_eq!(record.events.iter().filter(|event| event.name == "memory.waited").count(), 2);
    let calls = ["operator.batches_in", "operator.on_advance_calls"].map(|name| record.counter("scan", name));
    assert_eq!((calls, record.counter("run", "run.advances")), ([3, 1], 1));
    assert!(record.counter("scan", "runtime.step_micros") >= 600_000);
}

#[test]
fn a_request_that_fails_and_is_sent_again_is_counted() {
    let reads = vec![ReadRange::part(server::busy_once(), 0..10)];
    let graph = graph(1, reads, operator(|_, _| Ok(()), |_, _| Ok(())), vec![]);
    let registry = RecorderRegistry::new(Tier::CountersPlusEvents, 10);
    let graph = Graph { cache: Cache::alone(Store::with_recorder(4, registry.store())), ..graph };
    nautilus_runtime::run(graph, Limits { threads: 1, memory: 1000 }, &registry, &mut || false).unwrap();
    let record = registry.snapshot();
    let names = ["io.requests", "io.requests_repeated", "io.requests_failed", "io.bytes_read"];
    assert_eq!(names.map(|name| record.counter("store", name)), [2, 1, 1, 10]);
    let repeated = record.events.iter().find(|event| event.name == "request.repeated").unwrap();
    assert_eq!((repeated.operator_id, &repeated.fields[1]), ("store", &("attempt", Value::Number(2))));
}
