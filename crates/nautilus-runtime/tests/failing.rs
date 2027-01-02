//! Runs that end early: each ends soon, with the first error, leaves no thread of its own, no operator and no output, and
//! hands over what was recorded until then.

mod common;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use common::{Fault, How, Job, Order, Output, STAGES, Visit, graph, jobs, lock, operator, run, server};
use nautilus_core::physical::StateCost;
use nautilus_core::telemetry::{InstanceSnapshot, Value};
use nautilus_core::{Error, ErrorKind, Out, Payload, ReadRange, To};
use nautilus_runtime::{Graph, Limits, RecorderRegistry, Snapshot, Status};
use proptest::prelude::*;

/// The tests of this file count the threads of the process, so they take turns.
fn alone() -> MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    TURN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Threads that are no run's: the store keeps them for the process, and waits until they hold nothing of a run.
const OF_THE_PROCESS: [&str; 2] = ["nautilus-io", "nautilus-lookup"];

/// Whether a thread of this name belongs to a run.
fn is_of_a_run(name: &str) -> bool {
    name.starts_with("nautilus-") && !OF_THE_PROCESS.contains(&name.trim())
}

/// The names of the threads in this process that belong to a run.
#[cfg(target_os = "macos")]
fn engine_threads() -> Vec<String> {
    const PROC_PIDLISTTHREADS: libc::c_int = 6;
    let mut handles = [0u64; 4096];
    // SAFETY: both calls write at most as many bytes as they are told, and return how many they wrote.
    let ask = |what, about, to: *mut libc::c_void, size| unsafe {
        libc::proc_pidinfo(libc::getpid(), what, about, to, size as libc::c_int)
    };
    let found = ask(PROC_PIDLISTTHREADS, 0, handles.as_mut_ptr().cast(), size_of_val(&handles));
    let name = |handle: &u64| {
        // SAFETY: zero is a value for every field of this struct.
        let mut about: libc::proc_threadinfo = unsafe { std::mem::zeroed() };
        let size = size_of_val(&about);
        if ask(libc::PROC_PIDTHREADINFO, *handle, (&raw mut about).cast(), size) <= 0 {
            return String::new();
        }
        about.pth_name.iter().take_while(|c| **c != 0).map(|c| *c as u8 as char).collect()
    };
    let names = handles[..found as usize / size_of::<u64>()].iter().map(name);
    names.filter(|name| is_of_a_run(name)).collect()
}

#[cfg(target_os = "linux")]
fn engine_threads() -> Vec<String> {
    let tasks = std::fs::read_dir("/proc/self/task").unwrap();
    let names = tasks.flatten().filter_map(|task| std::fs::read_to_string(task.path().join("comm")).ok());
    names.filter(|name| is_of_a_run(name)).collect()
}

/// A thread that was joined can still be listed for a moment.
fn assert_no_thread() {
    let start = Instant::now();
    while !engine_threads().is_empty() {
        assert!(start.elapsed() < Duration::from_millis(200), "{:?}", engine_threads());
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Checks that a record says of a run what its error says, and returns the recorder that it blames.
fn blamed(record: &Snapshot, error: &Error) -> Option<(&'static str, usize)> {
    let is_error = error.kind != ErrorKind::Cancelled;
    assert_eq!(record.status, if is_error { Status::Failed } else { Status::Cancelled });
    let last = record.events.iter().filter(|event| ["operator.error", "run.cancelled"].contains(&event.name));
    let [last] = last.collect::<Vec<_>>()[..] else { panic!("{:?}", record.events) };
    let count = |name| record.instances.iter().flat_map(|of| &of.counters).filter(|(n, ..)| *n == name).count();
    assert_eq!((last.name == "operator.error", count("operator.errors")), (is_error, is_error as usize));
    if !is_error {
        return None;
    }
    assert!(last.fields.contains(&("message", Value::Text(error.message.clone()))), "{last:?}");
    let is_blamed = |of: &&InstanceSnapshot| of.counters.iter().any(|(name, ..)| *name == "operator.errors");
    let failed = record.instances.iter().find(is_blamed).unwrap();
    assert_eq!(failed.operator_id, last.operator_id);
    Some((failed.operator_id, failed.subtask_index))
}

/// Runs a job in which something goes wrong, by itself or because `cancel` says so, and returns how it ended.
fn check(job: &Job, cancel: &mut dyn FnMut() -> bool) -> Option<Error> {
    let ((graph, ledger), start) = (job.graph(), Instant::now());
    // A run that hangs ends as cancelled, which is not the error that the caller expects.
    let mut cancel = || cancel() || start.elapsed() > Duration::from_secs(10);
    let (result, record) = run(graph, Limits { threads: job.threads, memory: 1 << 30 }, &mut cancel);
    let failed = lock(&ledger).failed.unwrap_or(start);
    assert!(failed.elapsed() < Duration::from_secs(1), "ended {:?} after the fault", failed.elapsed());
    assert_no_thread();
    assert_eq!(Arc::strong_count(&ledger), 1, "an operator is left");
    assert!(!lock(&ledger).called_again);
    match result {
        Ok(tables) => {
            job.check(&tables, &record, &ledger);
            None
        }
        Err(error) => {
            assert_eq!(lock(&ledger).commits, 0, "{error}");
            let place = job.fault.filter(|_| error.kind != ErrorKind::Cancelled);
            assert_eq!(blamed(&record, &error), place.map(|fault| (STAGES[fault.stage], fault.instance)));
            // The call that failed is counted too.
            if let Some(Fault { stage, instance, after, .. }) = place {
                let of = record.of(STAGES[stage]).nth(instance).unwrap();
                let calls = of
                    .counters
                    .iter()
                    .filter(|(name, ..)| ["operator.batches_in", "operator.on_advance_calls"].contains(name));
                assert_eq!(calls.map(|(.., value)| value).sum::<u64>(), after as u64 + 1);
            }
            Some(error)
        }
    }
}

fn job() -> Job {
    let output =
        |visits: [Visit; 3], share| Output { order: Order::Overlapping, groups: 20, visits: visits.into(), share };
    let (held_by_scan, held_by_owners) =
        ([Visit::Hold, Visit::Hold, Visit::Pass], [Visit::Pass, Visit::Hold, Visit::Pass]);
    Job {
        threads: 4,
        scans: 4,
        middle: vec![(true, 3), (false, 4)],
        outputs: vec![output(held_by_scan, 10), output(held_by_owners, 10)],
        splits: 400,
        delay_us: 200,
        remote: None,
        fixed_bytes: 0,
        seed: 7,
        fault: None,
    }
}

#[test]
fn an_error_or_a_panic_in_any_stage_ends_the_run() {
    let _alone = alone();
    for stage in 0..4 {
        for how in [How::Error, How::Panic] {
            let fault = Some(Fault { stage, instance: 0, after: 2, how });
            let error = check(&Job { fault, ..job() }, &mut || false).expect("an error");
            let expected = [(ErrorKind::Data, "a bad tile"), (ErrorKind::Internal, "a fault")][how as usize];
            assert_eq!(error.kind, expected.0, "stage {stage}: {error}");
            assert!(error.message.contains(expected.1), "{error}");
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig { failure_persistence: None, max_shrink_time: 30_000, ..Default::default() })]

    /// The sinks are left out, because one that fails to commit cannot take back what another has committed.
    #[test]
    fn a_fault_anywhere_in_a_random_graph(job in jobs(), at in any::<[prop::sample::Index; 2]>(), after in 0usize..12,
                                          panics in any::<bool>()) {
        let _alone = alone();
        let stage = at[0].index(job.sink());
        let how = if panics { How::Panic } else { How::Error };
        let fault = Some(Fault { stage, instance: at[1].index(job.instances(stage)), after, how });
        // None if the instance was not called that often.
        if let Some(error) = check(&Job { fault, ..job }, &mut || false) {
            prop_assert!(["a bad tile", "a fault"].iter().any(|text| error.message.contains(text)), "{}", error);
        }
    }
}

#[test]
fn a_request_to_stop_ends_the_run_at_any_moment() {
    let _alone = alone();
    for looks in 0..4 {
        let (mut left, delay_us) = (looks, 20_000);
        let mut cancel = || {
            left -= 1;
            left < 0
        };
        for remote in [None, Some(3)] {
            let error = check(&Job { delay_us, remote, threads: 2, ..job() }, &mut cancel).expect("an error");
            assert_eq!(error.kind, ErrorKind::Cancelled);
        }
    }
}

/// Either all outputs of a cancelled run are there or none: here the request to stop comes while the first of two
/// sinks is committing.
#[test]
fn a_request_to_stop_does_not_come_between_two_commits() {
    let _alone = alone();
    let commits = Arc::new(AtomicUsize::new(0));
    let sink = || {
        let commits = commits.clone();
        let commit = move |_, _: &dyn Out| {
            std::thread::sleep(Duration::from_millis(150));
            commits.fetch_add(1, SeqCst);
            Ok(())
        };
        operator(|_, _| Ok(()), commit)
    };
    let graph = graph(1, vec![], operator(|_, _| Ok(()), |_, _| Ok(())), vec![sink(), sink()]);
    let mut calls = 0;
    let (result, record) = run(graph, Limits { threads: 1, memory: 1 << 20 }, &mut || {
        calls += 1;
        true
    });
    assert_eq!(record.status, Status::Completed);
    assert_eq!((result.is_ok(), commits.load(SeqCst), calls), (true, 2, 1));
}

#[test]
fn a_cancel_that_panics_leaves_no_thread() {
    let _alone = alone();
    let (graph, ledger) = Job { delay_us: 20_000, ..job() }.graph();
    let limits = Limits { threads: 4, memory: 1 << 30 };
    let registry = RecorderRegistry::new(Default::default(), 10);
    let mut cancel = || panic!("the caller's fault");
    let result = catch_unwind(AssertUnwindSafe(|| nautilus_runtime::run(graph, limits, &registry, &mut cancel)));
    assert!(result.is_err());
    assert_eq!(registry.snapshot().status, Status::Cancelled);
    assert_no_thread();
    assert_eq!((Arc::strong_count(&ledger), lock(&ledger).commits), (1, 0));
}

fn error_of(graph: Graph, memory: u64, cancel: &mut dyn FnMut() -> bool) -> Error {
    let start = Instant::now();
    let mut cancel = || cancel() || start.elapsed() > Duration::from_secs(5);
    let (result, record) = run(graph, Limits { threads: 2, memory }, &mut cancel);
    let error = result.unwrap_err();
    blamed(&record, &error);
    assert_no_thread();
    error
}

#[test]
fn a_missing_object_ends_the_run() {
    let _alone = alone();
    let missing = format!("{}/missing", server::address(0, 0, 0)).into();
    let scan = operator(|_, _| Ok(()), |_, _| Ok(()));
    let error = error_of(graph(3, vec![ReadRange::part(missing, 0..10)], scan, vec![]), 1 << 20, &mut || false);
    assert_eq!(error.kind, ErrorKind::Io, "{error}");
}

#[test]
fn a_request_to_stop_does_not_wait_for_a_server() {
    let _alone = alone();
    let scan = operator(|_, _| Ok(()), |_, _| Ok(()));
    let (graph, start) = (graph(20, vec![ReadRange::part(server::stalled(), 0..10)], scan, vec![]), Instant::now());
    let error = error_of(graph, 1 << 20, &mut || true);
    assert_eq!(error.kind, ErrorKind::Cancelled, "{error}");
    assert!(start.elapsed() < Duration::from_secs(1));
}

/// A fault of the store must not leave the run waiting for an answer. These ranges make its sums overflow.
#[test]
fn a_request_that_ends_without_an_answer_ends_the_run() {
    let _alone = alone();
    let part = |range| ReadRange::part(server::address(0, 0, 0), range);
    let reads = vec![part(u64::MAX - 20..u64::MAX - 10), part(u64::MAX - 10..u64::MAX - 5)];
    let scan = operator(|_, _| Ok(()), |_, _| Ok(()));
    let error = error_of(graph(1, reads, scan, vec![]), 1 << 20, &mut || false);
    assert_ne!(error.kind, ErrorKind::Cancelled, "the run would not have ended: {error}");
}

/// Two groups with 200 bytes of state, of which only one fits beside a split. When the first closes, the scan takes
/// over what `leased` says.
fn with_state(leased: impl Fn(&dyn Out) + Send + 'static) -> Error {
    let advance = move |mark, out: &dyn Out| {
        if mark == 1 {
            leased(out);
        }
        Ok(())
    };
    let mut graph = graph(4, vec![], operator(|_, _| Ok(()), advance), vec![]);
    graph.closes = [1, 4].into();
    graph.state = [(0, 1), (1, 4)].map(|(opens, closes)| StateCost { opens, closes, bytes: 200 }).into();
    error_of(graph, 300, &mut || false)
}

/// Without this the reader would wait for them for ever.
#[test]
fn bytes_that_no_lease_gives_back_are_an_error() {
    let _alone = alone();
    let error = with_state(|out| drop(out.lease(120)));
    assert_eq!(error.kind, ErrorKind::Internal, "{error}");
    assert!(error.message.contains("80 bytes"), "{error}");
}

#[test]
fn a_lease_of_more_than_was_paid_is_an_error() {
    let _alone = alone();
    let error = with_state(|out| drop(out.lease(201)));
    assert_eq!(error.kind, ErrorKind::Internal, "{error}");
    assert!(error.message.contains("scan"), "{error}");
}

/// A long call ends at the next payload that it wants to send.
#[test]
fn an_operator_cannot_send_after_the_run_has_failed() {
    let _alone = alone();
    let sent = Arc::new(AtomicUsize::new(0));
    let count = sent.clone();
    let scan = move |_, out: &dyn Out| {
        for _ in 0..100 {
            std::thread::sleep(Duration::from_millis(20));
            let state = nautilus_core::State {
                group: 0,
                block: None,
                keys: None,
                slots: None,
                columns: vec![],
                lease: nautilus_core::Lease::none(),
            };
            out.send(To::Instance { stage: 1, instance: 0 }, 0, Payload::State(state))?;
            count.fetch_add(1, SeqCst);
        }
        Ok(())
    };
    let sink = operator(|_, _| Err(Error::data("a bad tile")), |_, _| Ok(()));
    let error = error_of(graph(1, vec![], operator(scan, |_, _| Ok(())), vec![sink]), 1 << 20, &mut || false);
    assert_eq!(error.kind, ErrorKind::Data, "{error}");
    assert!(sent.load(SeqCst) < 5);
}
