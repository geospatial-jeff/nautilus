//! What the four stages cost beside the work itself: parts of the three target jobs, once through the stages and once
//! as a loop that calls the same decoder, program, reductions, encoders and sinks. The two take turns on one thread,
//! and its CPU time counts, so other load on the machine matters little. Fails if the stages take more than 1.05
//! times the loop, or give another result.
//!
//! `TARGETS_DATA` names the folder with the data of `benchmarks/targets`. Files are read before the clock starts.

use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use bytes::Bytes;
use nautilus_cache::Cache;
use nautilus_core::physical::{HeldBy, Labels, PhysicalPlan, Place};
use nautilus_core::plan::{Constant, Plan};
use nautilus_core::{
    Account, Error, FetchedBlock, Finished, Lease, Out, Payload, Rank, Reduction, Result, Split, Stage, To, ValueType,
};
use nautilus_engine::planner;
use nautilus_store::Store;
use serde_json::{Value, json};

#[global_allocator]
static ALLOCATOR: nautilus_runtime::allocator::Allocator = nautilus_runtime::allocator::Allocator;

/// Enough that each way has some turns that nothing disturbs, also on a busy machine.
const TURNS: usize = 30;
const LIMIT: f64 = 1.05;

/// The splits, each with the bytes of its blocks.
type Fetched = Vec<(Arc<Split>, Vec<Vec<Bytes>>)>;
type Tables = Vec<Option<RecordBatch>>;

fn main() {
    let data = PathBuf::from(std::env::var_os("TARGETS_DATA").expect("TARGETS_DATA names the data of the targets"));
    let mut slow = vec![];
    for (name, plan) in [("parquet", parquet as fn(&Path, &Path) -> PhysicalPlan), ("zarr", zarr), ("season", season)] {
        let ratio = compare(name, |out| plan(&data, out));
        slow.extend((ratio > LIMIT).then_some(name));
    }
    assert!(slow.is_empty(), "more than {LIMIT} times the loop: {}", slow.join(", "));
}

/// Runs a plan in both ways and returns the ratio of the shortest times. `plan` makes it for a folder of outputs.
fn compare(name: &str, plan: impl Fn(&Path) -> PhysicalPlan) -> f64 {
    let folder = tempfile::tempdir().unwrap();
    let first = plan(folder.path());
    let store = Store::new(1);
    let read = |split: &Split| {
        let block = |index| store.read_local(&split.reads[split.reads_of(index)]).unwrap();
        (Arc::new(split.clone()), (0..split.blocks.len()).map(block).collect())
    };
    let fetched: Fetched = first.splits.iter().map(read).collect();
    let mut times = [vec![], vec![]];
    for turn in 0..=TURNS {
        let results = [by_loop, by_stages].map(|run| {
            let folder = tempfile::tempdir().unwrap();
            let (seconds, tables) = run(plan(folder.path()), fetched.clone());
            (seconds, tables, files(folder.path()))
        });
        assert!(results[0].1 == results[1].1 && results[0].2 == results[1].2, "{name}: two results");
        // The first turn finds cold caches.
        if turn > 0 {
            times.iter_mut().zip(&results).for_each(|(all, (seconds, ..))| all.push(*seconds));
        }
    }
    let [by_loop, by_stages] = times.map(|mut all| {
        all.sort_by(f64::total_cmp);
        (all[0], all[TURNS / 2])
    });
    let ratio = by_stages.0 / by_loop.0;
    println!(
        "{name:8} loop {:.1} ms, stages {:.1} ms, ratio {ratio:.3} (medians {:.1} and {:.1} ms, ratio {:.3})",
        by_loop.0 * 1e3,
        by_stages.0 * 1e3,
        by_loop.1 * 1e3,
        by_stages.1 * 1e3,
        by_stages.1 / by_loop.1,
    );
    ratio
}

/// CPU seconds that `work` takes on this thread.
fn timed<T>(work: impl FnOnce() -> T) -> (f64, T) {
    let now = || {
        let mut time = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: the call writes to `time`, which is valid.
        assert_eq!(unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut time) }, 0);
        time.tv_sec as f64 + time.tv_nsec as f64 / 1e9
    };
    let start = now();
    let result = work();
    (now() - start, result)
}

fn by_loop(plan: PhysicalPlan, fetched: Fetched) -> (f64, Tables) {
    let closes = nautilus_operators::closing_ranks(&plan.outputs);
    let mut decoder = plan.source.decoder(&plan.wanted).unwrap();
    let typed = |name: &String| {
        let column = plan.source.schema().column(name).unwrap();
        (name.clone(), ValueType::from_arrow(&column.data_type).unwrap())
    };
    let columns: Vec<_> = plan.wanted.columns.iter().map(typed).collect();
    let expressions: Vec<_> = plan.outputs.iter().map(|output| output.columns.clone()).collect();
    let mut program = nautilus_expr::compile(&columns, &expressions).unwrap();
    // Per output one reduction, or one per block.
    let mut reductions: Vec<Vec<Box<dyn Reduction>>> = vec![];
    let mut sinks = vec![];
    for mut output in plan.outputs {
        let build =
            |place, closes: &Arc<[Rank]>| nautilus_reduce::build(&output.reduction, place, closes.clone(), None);
        reductions.push(match &output.held {
            HeldBy::Scan { closes } => vec![build(Place::Whole, closes).unwrap()],
            HeldBy::Owners { closes } => {
                (0..).zip(closes).map(|(block, closes)| build(Place::Block(block), closes).unwrap()).collect()
            }
        });
        output.sink.open().unwrap();
        sinks.push((output.sink.encoder().unwrap(), output.sink));
    }
    let (seconds, tables) = timed(|| -> Result<Tables> {
        for (rank, (split, blocks)) in fetched.into_iter().enumerate() {
            for (index, bytes) in blocks.into_iter().enumerate() {
                decoder.decode(&split, index, &bytes, &mut |chunk| {
                    program.run(chunk, &mut |output, strip| {
                        let places = &mut reductions[output];
                        let place = if places.len() == 1 { 0 } else { chunk.block as usize };
                        places[place].update(strip)
                    })
                })?;
            }
            let mark = rank as Rank + 1;
            if closes.contains(&mark) {
                for (places, (encoder, sink)) in reductions.iter_mut().zip(&mut sinks) {
                    for reduction in places {
                        for state in reduction.close(mark)? {
                            let Finished::Part(part) = reduction.finish(state)? else { unreachable!("nothing spills") };
                            sink.add(encoder.encode(part)?)?;
                        }
                    }
                }
            }
        }
        sinks.iter_mut().map(|(_, sink)| sink.commit()).collect()
    });
    (seconds, tables.unwrap())
}

fn by_stages(mut plan: PhysicalPlan, fetched: Fetched) -> (f64, Tables) {
    let closes = nautilus_operators::closing_ranks(&plan.outputs);
    plan.outputs.iter_mut().for_each(|output| output.sink.open().unwrap());
    let (end, outputs) = (fetched.len(), plan.outputs.len());
    let spill = nautilus_store::spill(None, None).unwrap();
    let mut stages =
        nautilus_operators::stages(&plan.source, &plan.wanted, plan.outputs, 1, end, None, &spill).unwrap();
    let out = Recorder { sent: RefCell::default(), tables: RefCell::new(vec![None; outputs]), account: Arc::new(Free) };
    let (seconds, done) = timed(|| -> Result<()> {
        for (rank, (split, blocks)) in fetched.into_iter().enumerate() {
            for (index, bytes) in blocks.into_iter().enumerate() {
                let fetched = FetchedBlock { split: split.clone(), index, bytes };
                stages[0].instances[0].on_data(0, Payload::Block(fetched), &out)?;
                out.deliver(&mut stages)?;
            }
            let mark = rank as Rank + 1;
            if closes.contains(&mark) || mark == end as Rank {
                for stage in 0..stages.len() {
                    for instance in 0..stages[stage].instances.len() {
                        stages[stage].instances[instance].on_advance(mark, &out)?;
                    }
                    out.deliver(&mut stages)?;
                }
            }
        }
        Ok(())
    });
    done.unwrap();
    (seconds, out.tables.into_inner())
}

/// Records what is sent, and hands it on in this order.
struct Recorder {
    sent: RefCell<VecDeque<(To, usize, Payload)>>,
    tables: RefCell<Tables>,
    account: Arc<Free>,
}

struct Free;
impl Account for Free {
    fn give_back(&self, _: u64) {}
}

impl Recorder {
    fn deliver(&self, stages: &mut [Stage]) -> Result<()> {
        loop {
            let Some((to, output, payload)) = self.sent.borrow_mut().pop_front() else { return Ok(()) };
            let (stage, instance) = match to {
                To::Instance { stage, instance } => (stage, instance),
                To::Any { stage } => (stage, 0),
            };
            stages[stage].instances[instance].on_data(output, payload, self)?;
        }
    }
}

impl Out for Recorder {
    fn send(&self, to: To, output: usize, payload: Payload) -> Result<()> {
        self.sent.borrow_mut().push_back((to, output, payload));
        Ok(())
    }
    fn send_away(&self, process: usize, _: To, _: usize, _: Payload, _: Lease) -> Result<()> {
        // The stages are built without a share, and then nothing leaves the process.
        Err(Error::internal(format!("a run on one process sends to process {process}")))
    }
    fn owe(&self, bytes: u64) -> Lease {
        self.lease(bytes)
    }
    fn lease(&self, bytes: u64) -> Lease {
        Lease::new(bytes, self.account.clone())
    }
    fn publish(&self, output: usize, table: RecordBatch) {
        self.tables.borrow_mut()[output] = Some(table);
    }
}

/// All files under a folder with their contents.
fn files(folder: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut found = BTreeMap::new();
    let mut folders = vec![folder.to_owned()];
    while let Some(next) = folders.pop() {
        for entry in std::fs::read_dir(next).unwrap().map(|entry| entry.unwrap().path()) {
            if entry.is_dir() {
                folders.push(entry);
            } else {
                found.insert(entry.strip_prefix(folder).unwrap().to_owned(), std::fs::read(&entry).unwrap());
            }
        }
    }
    found
}

/// Plans a document of `nautilus-core/tests/plans` after `change` has put in the places of the data.
fn planned(document: &str, change: impl FnOnce(&mut Value), constants: &[Constant]) -> PhysicalPlan {
    let mut document = serde_json::from_str(document).unwrap();
    change(&mut document);
    let plan = Plan::from_json(&document.to_string()).unwrap();
    planner::plan(&plan, constants, &Cache::alone(Store::new(1)), 1).unwrap().physical
}

/// 4M rows of 1,000 keys.
fn parquet(data: &Path, _: &Path) -> PhysicalPlan {
    let path = json!(data.join("parquet/input/part-0000.parquet"));
    let document = include_str!("../../nautilus-core/tests/plans/parquet.json");
    planned(document, |plan| plan["nodes"][0]["read_parquet"]["path"] = path, &[])
}

/// The first chunks of the array.
fn zarr(data: &Path, _: &Path) -> PhysicalPlan {
    let path = json!(data.join("zarr/input.zarr"));
    let document = include_str!("../../nautilus-core/tests/plans/zarr.json");
    let mut plan = planned(document, |plan| plan["nodes"][0]["read_zarr"]["path"] = path, &[]);
    plan.splits.truncate(12);
    plan.outputs[0].held = HeldBy::Scan { closes: vec![plan.splits.len() as Rank].into() };
    plan
}

/// One row of tiles of every scene, with fields of about 50 x 50 pixels.
fn season(data: &Path, out: &Path) -> PhysicalPlan {
    let manifest: Value = serde_json::from_slice(&std::fs::read(data.join("s2/manifest-S.json")).unwrap()).unwrap();
    let scenes = manifest["scenes"].as_array().unwrap();
    let number = |name: &str| -> ArrayRef {
        Arc::new(Int64Array::from_iter_values(scenes.iter().map(|scene| scene[name].as_i64().unwrap())))
    };
    let months = scenes.iter().map(|scene| scene["month"].as_str().unwrap());
    let mut table: Vec<(&str, ArrayRef)> = vec![
        ("month", Arc::new(StringArray::from_iter_values(months))),
        ("iso_year", number("iso_year")),
        ("iso_week", number("iso_week")),
    ];
    for band in ["red", "nir"] {
        let file = |scene: &Value| data.join("s2/mirror").join(scene["bands"][band]["key"].as_str().unwrap());
        let files = scenes.iter().map(|scene| file(scene).to_str().unwrap().to_owned());
        table.push((band, Arc::new(StringArray::from_iter_values(files))));
    }
    let (height, width) = (1024, 6144);
    let field = |at: usize| {
        let (row, column) = (at / width, at % width);
        if row % 48 == 0 || column % 49 == 0 { 0 } else { (row / 48 * 126 + column / 49 + 1) as i32 }
    };
    let fields: Vec<_> = (0..height * width).map(field).collect();
    let constants = [
        Constant::Table(RecordBatch::try_from_iter(table).unwrap()),
        Constant::Raster(Arc::new(Labels::new(&fields, [height, width], Some(0)).unwrap())),
    ];
    let document = include_str!("../../nautilus-core/tests/plans/season.json");
    let change = |plan: &mut Value| {
        let window = &mut plan["nodes"][0]["read_geotiff"]["window"];
        window["height"] = json!(height);
        window["width"] = json!(width);
        plan["outputs"][0]["sink"]["write_zarr"]["path"] = json!(out.join("monthly.zarr"));
        plan["outputs"][1]["sink"]["write_parquet"]["path"] = json!(out.join("weekly.parquet"));
    };
    planned(document, change, &constants)
}
