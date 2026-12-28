//! Groups that close in the middle of the input, while splits after them are already under way.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};
use std::time::{Duration, Instant};

use common::{Job, graph, jobs, operator, server};
use nautilus_core::{ErrorKind, Lease, Native, Out, Payload, ReadRange, Split, Stage, State, To};
use nautilus_runtime::{Graph, Limits, run};
use nautilus_store::Store;
use proptest::prelude::*;

/// Runs a job that must succeed. A run that hangs is cancelled, and that is an error.
fn check(job: &Job, memory: u64) {
    let ((graph, ledger), start) = (job.graph(), Instant::now());
    let report = run(graph, Limits { threads: job.threads, memory }, &mut || start.elapsed() > Duration::from_secs(10));
    let report = report.unwrap_or_else(|error| panic!("{error}"));
    assert!(report.peak_paid_bytes <= memory);
    job.check(&report, &ledger);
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
        let error = run(job.graph().0, limits, &mut || false).unwrap_err();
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
        Payload::State(State { group: 0, block: None, columns, lease: Lease::none() })
    };
    let value_of = |payload: Payload| match payload {
        Payload::Split(split) => split.split.item as u64,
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
    let stage = |name, keyed, instances| Stage { name, keyed, instances };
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
        outputs: 0,
        store: Store::new(1),
    };
    let start = Instant::now();
    let limits = Limits { threads: 12, memory: 500 };
    let report = run(graph, limits, &mut || start.elapsed() > Duration::from_secs(60)).unwrap();
    assert_eq!(sum.load(SeqCst), SPLITS * (SPLITS - 1) / 2);
    let calls: Vec<_> = report.stages.iter().map(|stage| stage.calls).collect();
    // Each instance is told every advance of its stage, and an owner sends one payload for each.
    let told: Vec<_> = calls.iter().zip([SPLITS, SPLITS, 0, 0]).map(|(calls, payloads)| calls - payloads).collect();
    assert!(told[1] >= 5 && told[1] % 5 == 0, "{calls:?}");
}

/// Longer than the reader waits before it asks whether any bytes can still come back.
#[test]
fn the_reader_waits_for_a_slow_split() {
    let slow = |_, _: &dyn Out| {
        std::thread::sleep(Duration::from_millis(200));
        Ok(())
    };
    let graph = graph(3, vec![], operator(slow, |_, _| Ok(())), vec![]);
    let report = run(graph, Limits { threads: 2, memory: 100 }, &mut || false).unwrap();
    assert!(report.waited_for_memory_seconds > 0.3, "{}", report.waited_for_memory_seconds);
    // It is told to advance once.
    assert_eq!((report.stages[0].calls, report.advances), (4, 1));
    assert!(report.stages[0].busiest_seconds >= 0.6);
}

#[test]
fn a_request_that_is_sent_again_is_counted() {
    let reads = vec![ReadRange::part(server::busy_once(), 0..10)];
    let graph = graph(1, reads, operator(|_, _| Ok(()), |_, _| Ok(())), vec![]);
    let report = run(graph, Limits { threads: 1, memory: 1000 }, &mut || false).unwrap();
    assert_eq!((report.requests, report.repeated_requests, report.bytes_read), (2, 1, 10));
}
