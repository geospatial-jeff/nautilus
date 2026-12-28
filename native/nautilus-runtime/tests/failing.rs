//! Runs that end early.

mod common;

use std::time::{Duration, Instant};

use common::Job;
use nautilus_core::{Error, ErrorKind, Operator, Out, Payload, Rank, Result};
use nautilus_runtime::{Limits, run};

/// Behaves like the operator it replaces until a payload that it cannot stand.
struct Fails {
    inner: Box<dyn Operator>,
    left: usize,
    panics: bool,
}
impl Operator for Fails {
    fn on_data(&mut self, output: usize, payload: Payload, out: &dyn Out) -> Result<()> {
        if self.left == 0 {
            if self.panics {
                panic!("a fault");
            }
            return Err(Error::data("a bad tile"));
        }
        self.left -= 1;
        self.inner.on_data(output, payload, out)
    }
    fn on_advance(&mut self, mark: Rank, out: &dyn Out) -> Result<()> {
        self.inner.on_advance(mark, out)
    }
}

fn job() -> Job {
    Job { group_of_rank: (0..400).map(|rank| rank / 20).collect(), threads: 4, delay_us: 200, seed: 7 }
}

#[test]
fn an_error_or_a_panic_in_any_stage_ends_the_run() {
    for stage in 0..4 {
        for panics in [false, true] {
            let mut graph = job().graph();
            let instance = graph.stages[stage].instances.remove(0);
            graph.stages[stage].instances.insert(0, Box::new(Fails { inner: instance, left: 2, panics }));
            let start = Instant::now();
            let error = run(graph, Limits { threads: 4, memory: 1 << 30 }, &mut || false).unwrap_err();
            assert!(start.elapsed() < Duration::from_secs(1));
            let expected = if panics { ErrorKind::Internal } else { ErrorKind::Data };
            assert_eq!(error.kind, expected, "stage {stage}: {error}");
        }
    }
}

#[test]
fn a_cancelled_run_ends() {
    let start = Instant::now();
    let mut job = job();
    job.delay_us = 20_000;
    let error = run(job.graph(), Limits { threads: 2, memory: 1 << 30 }, &mut || true).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Cancelled);
    assert!(start.elapsed() < Duration::from_secs(1));
}
