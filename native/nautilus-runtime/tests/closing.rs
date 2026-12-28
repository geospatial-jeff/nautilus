//! Groups that close in the middle of the input, while splits after them are already under way.

mod common;

use common::{Job, values};
use nautilus_runtime::{Limits, run};
use proptest::prelude::*;

/// Groups follow each other, and neighbours overlap: a week goes on after the first scenes of the next month's.
fn jobs() -> impl Strategy<Value = Job> {
    let groups = prop::collection::vec((0u32..4, 1usize..6), 0..12);
    (groups, 1usize..12, prop::sample::select(vec![0u64, 50, 400]), any::<u64>()).prop_map(
        |(parts, threads, delay_us, seed)| {
            let of_part = parts.iter().enumerate().map(|(at, (back, n))| (at as u32 / 2 + 3 - back.min(&3), *n));
            let group_of_rank = of_part.flat_map(|(group, n)| std::iter::repeat_n(group, n)).collect();
            Job { group_of_rank, threads, delay_us, seed }
        },
    )
}

fn check(job: &Job, memory: u64) {
    let report = run(job.graph(), Limits { threads: job.threads, memory }, &mut || false).unwrap();
    assert_eq!(report.unreturned_bytes, 0);
    assert!(report.peak_paid_bytes <= memory);
    for table in report.tables {
        let table = table.unwrap();
        let mut found: Vec<_> = values(&table, 1).into_iter().zip(values(&table, 0)).collect();
        found.sort();
        let expected = job.group_of_rank.iter().enumerate().map(|(rank, group)| (rank as u64, *group as u64));
        assert!(found.iter().copied().eq(expected), "{found:?}");
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 300, ..Default::default() })]

    /// Each value must be in exactly one result, that of its group, whether the scan or an owner held it. With the
    /// smallest limit that is accepted the reader waits all the time, and must not wait for ever.
    #[test]
    fn every_value_is_in_exactly_one_result(job in jobs(), tight in any::<bool>()) {
        check(&job, if tight { job.smallest_limit() } else { 1 << 30 });
    }
}

#[test]
fn a_limit_that_is_too_small_is_refused_with_the_sizes() {
    let job = Job { group_of_rank: vec![0, 0, 1, 0, 1, 2], threads: 4, delay_us: 0, seed: 1 };
    let memory = job.smallest_limit() - 1;
    let error = run(job.graph(), Limits { threads: 4, memory }, &mut || false).unwrap_err();
    assert_eq!(error.kind, nautilus_core::ErrorKind::Memory);
    assert!(error.message.contains("open state"), "{error}");
}
