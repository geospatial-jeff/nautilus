//! Groups that close in the middle of the input, while splits after them are already under way.

mod common;

use std::time::{Duration, Instant};

use common::{Job, jobs};
use nautilus_core::ErrorKind;
use nautilus_runtime::{Limits, run};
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
