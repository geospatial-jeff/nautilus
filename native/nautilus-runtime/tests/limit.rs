//! The limit is a promise about the resident memory of the process. This runs a graph that allocates what it has paid
//! for, much more in total than the limit, and asks the operating system all the time how much is resident.
//!
//! The only test of its file, because it measures the whole process.

mod common;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use common::{mix, operator, run};
use nautilus_cache::Cache;
use nautilus_core::physical::{Place, StateCost};
use nautilus_core::{
    Error, ErrorKind, FetchedBlock, Lease, Native, Out, Payload, Rank, Result, Split, Stage, State, To,
};
use nautilus_runtime::{Graph, Limits, allocator, memory};
use nautilus_store::Store;

#[global_allocator]
static ALLOCATOR: allocator::Allocator = allocator::Allocator;

const THREADS: usize = 8;
const OWNERS: usize = 4;
const SPLITS: u64 = 2500;
const SPLITS_PER_GROUP: u64 = 50;
/// Bytes that each owner holds of a group.
const STATE: usize = 4 << 20;
const LIMIT: u64 = 600_000_000;

fn state(group: u32, bytes: Vec<u8>, lease: Lease) -> Payload {
    Payload::State(State { group, place: Place::Whole, columns: vec![u8::values(bytes)], keys: None, lease })
}

/// From 40 KB to 8 MB, so that blocks of every kind come and go: small, counted and mapped ones.
fn decoded_bytes(rank: u64) -> u64 {
    (40_000 << (mix(&[rank]) % 8)) + mix(&[rank, 1]) % 40_000
}

/// The scan decodes, the owners fold into arrays, and encoders get those. `fails_at` is a split that is damaged.
fn graph(fails_at: Option<u64>) -> Graph {
    let scan = move |payload, out: &dyn Out| {
        let Payload::Block(FetchedBlock { split, .. }) = payload else { panic!("{payload:?}") };
        let rank = split.item as u64;
        if Some(rank) == fails_at {
            return Err(Error::data("a bad tile"));
        }
        let cells = vec![rank as u8 | 1; split.decoded_bytes as usize];
        let to = To::Instance { stage: 1, instance: rank as usize % OWNERS };
        out.send(to, 0, state((rank / SPLITS_PER_GROUP) as u32, cells, Lease::none()))
    };
    let owner = || {
        let held = Arc::new(Mutex::new(BTreeMap::<u32, Vec<u8>>::new()));
        let folded = held.clone();
        let on_data = move |payload, _: &dyn Out| {
            let Payload::State(state) = payload else { panic!("{payload:?}") };
            let cells = u8::slice(&state.columns[0]).unwrap();
            let mut held = held.lock().unwrap();
            let sums = held.entry(state.group).or_insert_with(|| vec![0; STATE]);
            sums.iter_mut().zip(cells).for_each(|(sum, cell)| *sum = sum.wrapping_add(*cell));
            Ok(())
        };
        let mut passed = 0;
        let on_advance = move |mark: Rank, out: &dyn Out| -> Result<()> {
            for group in passed / SPLITS_PER_GROUP..mark / SPLITS_PER_GROUP {
                let sums = folded.lock().unwrap().remove(&(group as u32)).unwrap_or_default();
                out.send(To::Any { stage: 2 }, 0, state(group as u32, sums, out.lease(STATE as u64)))?;
            }
            passed = mark;
            Ok(())
        };
        operator(on_data, on_advance)
    };
    let nothing = |_, _: &dyn Out| Ok(());
    let split = |rank| Split { item: rank as u32, blocks: vec![0], reads: vec![], decoded_bytes: decoded_bytes(rank) };
    let stage = |name, keyed, instances| Stage { name, op_class: "Calls", keyed, instances };
    let groups = (0..SPLITS / SPLITS_PER_GROUP).map(|group| (group * SPLITS_PER_GROUP, (group + 1) * SPLITS_PER_GROUP));
    Graph {
        splits: (0..SPLITS).map(split).collect(),
        stages: vec![
            stage("scan", false, (0..THREADS).map(|_| operator(scan, nothing)).collect()),
            stage("state", true, (0..OWNERS).map(|_| owner()).collect()),
            stage("encode", false, (0..THREADS).map(|_| operator(|_, _| Ok(()), nothing)).collect()),
        ],
        closes: groups.clone().map(|(_, closes)| closes).collect(),
        state: groups.map(|(opens, closes)| StateCost { opens, closes, bytes: (STATE * OWNERS) as u64 }).collect(),
        fixed_bytes: memory::resident_bytes(),
        outputs: vec![],
        cache: Cache::alone(Store::new(1)),
        remote: None,
    }
}

/// The largest resident size while `work` runs, from a sample every millisecond. Not the record's
/// `memory.resident_bytes`, which macOS overstates for a graph like this one.
fn peak_resident_bytes<T>(work: impl FnOnce() -> T) -> (T, u64) {
    let is_over = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let sampler = scope.spawn(|| {
            let mut peak = 0;
            while !is_over.load(Relaxed) {
                peak = peak.max(memory::resident_bytes());
                std::thread::sleep(Duration::from_millis(1));
            }
            peak
        });
        let result = work();
        is_over.store(true, Relaxed);
        (result, sampler.join().unwrap())
    })
}

#[test]
fn resident_memory_stays_within_a_tenth_of_the_limit() {
    let limits = Limits { threads: THREADS, memory: LIMIT };
    let all: u64 = (0..SPLITS).map(decoded_bytes).sum();
    assert!(all > 5 * LIMIT, "{all}");
    let before = allocator::live();

    let ((result, record), resident) = peak_resident_bytes(|| run(graph(None), limits, &mut || false));
    result.unwrap();
    let [paid, live, recorded, unreturned] = ["paid", "live", "resident", "unreturned"]
        .map(|of| record.gauge("run", &format!("memory.{of}_bytes")).unwrap());
    assert!(paid.max <= LIMIT);
    assert!(live.max > LIMIT / 2, "the run used only {} bytes", live.max);
    assert!(resident > LIMIT / 2 && recorded.max > LIMIT / 2);
    assert!(resident <= LIMIT / 10 * 11, "{resident} bytes were resident");
    assert!(record.counter("run", "memory.wait_micros") > 0);
    assert_eq!((unreturned.max, live.last, allocator::live()), (0, before, before));

    let error = run(graph(Some(SPLITS / 2)), limits, &mut || false).0.unwrap_err();
    assert_eq!((error.kind, allocator::live()), (ErrorKind::Data, before));
}
