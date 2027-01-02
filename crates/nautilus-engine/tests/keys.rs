//! Keys along the dimensions of a Zarr array, from the files to the result, against a loop over all cells.

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use arrow::array::{AsArray, RecordBatch};
use arrow::datatypes::{DataType, Float64Type, Int64Type};
use common::{Files, Random, plan, registry, zarr};
use nautilus_core::physical::KeyLayout;
use nautilus_engine::{Options, run};
use serde_json::{Value, json};

const NAMES: [&str; 3] = ["time", "latitude", "longitude"];
const SHAPE: [u64; 3] = [6, 5, 7];
const CHUNK: [u64; 3] = [2, 3, 4];

/// A group on disk whose cells are small integers, with a coordinate for each dimension, `month` and `odd` along time,
/// and `region` along latitude. `month` is the same for all steps of a chunk, `odd` is not.
struct Input {
    folder: tempfile::TempDir,
    cells: Vec<f32>,
    along: BTreeMap<&'static str, (usize, Vec<f64>)>,
}

impl Input {
    fn new() -> Input {
        let mut random = Random(9);
        let cells: Vec<_> = (0..SHAPE.iter().product()).map(|_| random.below(100) as f32).collect();
        let along = BTreeMap::from([
            ("time", (0, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
            ("month", (0, vec![5.0, 5.0, 6.0, 6.0, 5.0, 5.0])),
            ("odd", (0, vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0])),
            ("latitude", (1, vec![60.0, 59.5, 59.0, 58.5, 58.0])),
            ("region", (1, vec![1.0, 2.0, 1.0, 2.0, 2.0])),
            ("longitude", (2, (0..7).map(f64::from).collect())),
        ]);
        let mut files = Files::default();
        zarr(&mut files, "input.zarr/v", &SHAPE, &CHUNK, "float32", &NAMES, &[]);
        let group = json!({"zarr_format": 3, "node_type": "group", "attributes": {}});
        files.files.insert("input.zarr/zarr.json".into(), group.to_string().into_bytes());
        for (name, (axis, values)) in &along {
            let bytes: Vec<_> = values.iter().flat_map(|value| value.to_le_bytes()).collect();
            let size = [values.len() as u64];
            zarr(&mut files, &format!("input.zarr/{name}"), &size, &size, "float64", &[NAMES[*axis]], &bytes);
        }
        let chunks = [0, 1, 2].map(|axis| SHAPE[axis].div_ceil(CHUNK[axis]));
        for at in 0..chunks.iter().product() {
            let chunk = [at / chunks[1] / chunks[2], at / chunks[2] % chunks[1], at % chunks[2]];
            let mut bytes = vec![];
            for cell in 0..CHUNK.iter().product::<u64>() {
                let inside = [cell / CHUNK[1] / CHUNK[2], cell / CHUNK[2] % CHUNK[1], cell % CHUNK[2]];
                let place = [0, 1, 2].map(|axis| chunk[axis] * CHUNK[axis] + inside[axis]);
                let is_there = (0..3).all(|axis| place[axis] < SHAPE[axis]);
                let value = if is_there { cells[index(place)] } else { -1.0 };
                bytes.extend(value.to_le_bytes());
            }
            let [time, row, column] = chunk;
            files
                .files
                .insert(format!("input.zarr/v/c/{time}/{row}/{column}"), zstd::bulk::compress(&bytes, 0).unwrap());
        }
        let folder = tempfile::tempdir().unwrap();
        for (name, bytes) in &files.files {
            let path = folder.path().join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, bytes).unwrap();
        }
        Input { folder, cells, along }
    }

    fn document(&self, keys: &[&str], sink: Value) -> Value {
        json!({
            "version": 2,
            "nodes": [
                {"read_zarr": {"path": self.folder.path().join("input.zarr")}},
                {"group_by": {"input": 0, "keys": keys, "aggregates": [
                    {"name": "total", "function": "sum", "value": {"column": "v"}},
                    {"name": "n", "function": "count", "value": {"column": "v"}}]}}
            ],
            "outputs": [{"input": 1, "sink": sink}]
        })
    }

    /// Sum and count per value of the keys, the values as integers of quarters so that they have an order.
    fn expected(&self, keys: &[&str]) -> BTreeMap<Vec<i64>, (f64, i64)> {
        let mut found = BTreeMap::new();
        for at in 0..self.cells.len() as u64 {
            let place = [at / SHAPE[1] / SHAPE[2], at / SHAPE[2] % SHAPE[1], at % SHAPE[2]];
            let value = |key: &&str| {
                let (axis, values) = &self.along[key];
                quarters(values[place[*axis] as usize])
            };
            let of = found.entry(keys.iter().map(value).collect()).or_insert((0.0, 0));
            *of = (of.0 + f64::from(self.cells[at as usize]), of.1 + 1);
        }
        found
    }
}

fn index([time, row, column]: [u64; 3]) -> usize {
    ((time * SHAPE[1] + row) * SHAPE[2] + column) as usize
}

fn quarters(value: f64) -> i64 {
    (value * 4.0) as i64
}

fn rows(table: &RecordBatch, keys: &[&str]) -> BTreeMap<Vec<i64>, (f64, i64)> {
    let column = |name: &str, to| arrow::compute::cast(table.column_by_name(name).unwrap(), &to).unwrap();
    let keys: Vec<_> = keys.iter().map(|key| column(key, DataType::Float64)).collect();
    let (total, n) = (column("total", DataType::Float64), column("n", DataType::Int64));
    let row = |at| {
        let key = keys.iter().map(|key| quarters(key.as_primitive::<Float64Type>().value(at))).collect();
        (key, (total.as_primitive::<Float64Type>().value(at), n.as_primitive::<Int64Type>().value(at)))
    };
    let found: BTreeMap<_, _> = (0..table.num_rows()).map(row).collect();
    assert_eq!(found.len(), table.num_rows(), "a group occurs twice");
    found
}

#[test]
fn tables_equal_a_loop_over_all_cells() {
    let input = Input::new();
    for keys in [
        &["time"][..],
        &["month"],
        &["odd"],
        &["latitude"],
        &["region"],
        &["longitude"],
        &["month", "latitude"],
        &["region", "month"],
        &[],
    ] {
        for threads in [1, 4] {
            let document = input.document(keys, json!("collect")).to_string();
            let options = Options { threads: Some(threads), ..Options::default() };
            let tables = run(&document, &[], options, &registry(), &mut || false).unwrap();
            let table = tables[0].as_ref().unwrap();
            assert_eq!(rows(table, keys), input.expected(keys), "{keys:?} on {threads} threads");
        }
    }
}

/// The coordinates of all dimensions are places in a block, in whatever order they are given.
#[test]
fn the_sum_over_time_is_an_array_although_the_dimensions_have_coordinates() {
    let input = Input::new();
    let out = input.folder.path().join("out.zarr");
    let document = input.document(&["longitude", "latitude"], json!({"write_zarr": {"path": out}})).to_string();
    run(&document, &[], Options { threads: Some(4), ..Options::default() }, &registry(), &mut || false).unwrap();

    let expected = input.expected(&["latitude", "longitude"]);
    let (_, latitudes) = &input.along["latitude"];
    let mut seen = 0;
    for (row, column) in (0..2).flat_map(|row| (0..2).map(move |column| (row, column))) {
        let chunk = floats(&out.join(format!("total/c/{row}/{column}")), CHUNK[1] * CHUNK[2]);
        for (at, value) in (0..).zip(chunk) {
            let (y, x) = (row * CHUNK[1] + at / CHUNK[2], column * CHUNK[2] + at % CHUNK[2]);
            if y < SHAPE[1] && x < SHAPE[2] {
                assert_eq!(value, expected[&vec![quarters(latitudes[y as usize]), 4 * x as i64]].0, "at {y}, {x}");
                seen += 1;
            }
        }
    }
    assert_eq!(seen, SHAPE[1] * SHAPE[2]);
}

fn floats(path: &Path, cells: u64) -> Vec<f64> {
    let bytes = zstd::bulk::decompress(&fs::read(path).unwrap(), 8 * cells as usize).unwrap();
    bytes.as_chunks().0.iter().map(|bytes| f64::from_le_bytes(*bytes)).collect()
}

/// What the choice of a layout depends on: along what the key varies, and which values it has.
#[test]
fn the_layout_follows_from_where_the_key_varies() {
    let mut files = Files::default();
    let input = Input::new();
    for entry in walk(&input.folder.path().join("input.zarr")) {
        let name = entry.strip_prefix(input.folder.path()).unwrap().to_str().unwrap().to_string();
        files.files.insert(name, fs::read(&entry).unwrap());
    }
    let layouts = |keys: &[&str]| {
        let mut document = input.document(keys, json!({"write_zarr": {"path": "out.zarr"}}));
        document["nodes"][0]["read_zarr"]["path"] = json!("input.zarr");
        if keys.len() == 1 {
            document["outputs"][0]["sink"] = json!("collect");
        }
        let found = plan(&document, &[], &files, 4)?;
        let spec = &found.outputs[0].reduction;
        let within = spec.keys.iter().map(|(name, layout)| match layout {
            KeyLayout::Cell { dimension } => format!("{name}: cell {dimension}"),
            KeyLayout::Axis { dimension, values, .. } => format!("{name}: axis {dimension}, {}", values.len()),
            _ => format!("{name}: other"),
        });
        let outer = spec.group_keys.iter().map(|(name, values)| format!("{name}: item, {}", values.len()));
        nautilus_core::Result::Ok(outer.chain(within).collect::<Vec<_>>())
    };
    assert_eq!(layouts(&["month"]).unwrap(), ["month: item, 2"]);
    assert_eq!(layouts(&["odd"]).unwrap(), ["odd: axis 0, 2"]);
    assert_eq!(layouts(&["region"]).unwrap(), ["region: axis 1, 2"]);
    let of_month = layouts(&["longitude", "month", "latitude"]).unwrap();
    assert_eq!(of_month, ["month: item, 2", "latitude: cell 1", "longitude: cell 2"]);
    // Two rows of cells are one region, so this is no array of places.
    assert!(layouts(&["region", "longitude"]).is_err());
}

fn walk(folder: &Path) -> Vec<std::path::PathBuf> {
    let inside = fs::read_dir(folder).unwrap().map(|entry| entry.unwrap().path());
    inside.flat_map(|path| if path.is_dir() { walk(&path) } else { vec![path] }).collect()
}
