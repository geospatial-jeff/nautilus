//! Inputs for the tests of the planner: small files, and headers of large ones.
#![allow(dead_code, reason = "each test uses a part")]

pub mod cluster;

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::{Arc, Mutex};

use arrow::array::{ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray};
use bytes::Bytes;
use nautilus_core::physical::{HeldBy, KeyLayout, Labels, PhysicalPlan};
use nautilus_core::plan::{Constant, Plan};
use nautilus_core::{Error, Fetch, ReadRange, Result};
use nautilus_engine::RecorderRegistry;
use nautilus_engine::deal::Deal;
use nautilus_engine::planner::{self, Outline, Planned};
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;
use serde_json::{Value, json};

/// A registry for a run, whose record a test may look at.
pub fn registry() -> Arc<RecorderRegistry> {
    RecorderRegistry::new(Default::default(), 10)
}

/// Numbers that look random and are the same in every run.
pub struct Random(pub u64);

impl Random {
    pub fn below(&mut self, end: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % end
    }
    pub fn one_of<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len() as u64) as usize]
    }
}

/// Files in memory. Remembers what is asked for, so that a test can say what planning reads.
#[derive(Default)]
pub struct Files {
    pub files: BTreeMap<String, Vec<u8>>,
    pub reads: Mutex<Vec<ReadRange>>,
}

impl Fetch for Files {
    fn read(&self, reads: &[ReadRange]) -> Result<Vec<Bytes>> {
        self.reads.lock().unwrap().extend_from_slice(reads);
        let one = |read: &ReadRange| match (self.files.get(&*read.object), &read.range) {
            (Some(file), Some(range)) => {
                let end = |at: u64| (at as usize).min(file.len());
                Ok(Bytes::copy_from_slice(&file[end(range.start)..end(range.end)]))
            }
            (Some(file), None) => Ok(Bytes::copy_from_slice(file)),
            (None, None) => Ok(Bytes::new()),
            (None, Some(_)) => Err(Error::io(format!("{}: no such file", read.object))),
        };
        reads.iter().map(one).collect()
    }

    fn list(&self, address: &str) -> Result<Vec<(String, u64)>> {
        let under = |name: &&String| name.as_str() == address || name.starts_with(&format!("{address}/"));
        let found: Vec<_> = self.files.keys().filter(under).map(|n| (n.clone(), self.files[n].len() as u64)).collect();
        if found.is_empty() { Err(Error::io(format!("{address}: no such file"))) } else { Ok(found) }
    }

    fn folders(&self, address: &str) -> Result<Vec<String>> {
        let inside = self.files.keys().filter_map(|name| name.strip_prefix(&format!("{address}/"))?.split_once('/'));
        let mut found: Vec<_> = inside.map(|(folder, _)| folder.to_string()).collect();
        found.dedup();
        Ok(found)
    }
}

/// Where [`tiff_header`] puts the tiles.
pub fn tile_ranges(count: usize, sizes: &[usize]) -> Vec<Range<u64>> {
    let mut end = 8 + 2 + 12 * ENTRIES + 4 + 8 * count;
    let range = |size: &usize| {
        let start = end + 8;
        end = start + size;
        start as u64..end as u64
    };
    sizes.iter().map(range).collect()
}

const ENTRIES: usize = 11;

/// The header of a tiled TIFF with deflate and predictor 2, as the season's files are. The tiles follow it, `sizes`
/// bytes each, with 8 bytes before each one.
pub fn tiff_header([height, width]: [usize; 2], tile: usize, bytes: usize, sizes: &[usize]) -> Vec<u8> {
    let count = height.div_ceil(tile) * width.div_ceil(tile);
    assert_eq!(sizes.len(), count);
    let (short, long) = (|v: usize| (3u16, 1u32, v as u32), |v: usize| (4u16, 1u32, v as u32));
    let index = 8 + 2 + 12 * ENTRIES + 4;
    // One value is in the entry itself, more are at the place that it names.
    let list = |at: usize, first: usize| if count == 1 { long(first) } else { (4, count as u32, at as u32) };
    let offsets: Vec<_> = tile_ranges(count, sizes).into_iter().map(|range| range.start as usize).collect();
    let entries: [_; ENTRIES] = [
        (256u16, long(width)),
        (257, long(height)),
        (258, short(8 * bytes)),
        (259, short(8)),
        (262, short(1)),
        (277, short(1)),
        (317, short(2)),
        (322, long(tile)),
        (323, long(tile)),
        (324, list(index, offsets[0])),
        (325, list(index + 4 * count, sizes[0])),
    ];
    let mut file = b"II*\0\x08\0\0\0".to_vec();
    file.extend((ENTRIES as u16).to_le_bytes());
    for (tag, (kind, count, value)) in entries {
        file.extend(tag.to_le_bytes().into_iter().chain(kind.to_le_bytes()));
        file.extend(count.to_le_bytes().into_iter().chain(value.to_le_bytes()));
    }
    file.extend([0; 4]);
    file.extend(offsets.iter().chain(sizes).flat_map(|&v| (v as u32).to_le_bytes()));
    file
}

/// A whole TIFF: [`tiff_header`] and the tiles.
pub fn tiff(pixels: &[u16], size: [usize; 2], tile: usize, bytes: usize) -> Vec<u8> {
    let [height, width] = size;
    let mut tiles = vec![];
    for (top, left) in (0..height).step_by(tile).flat_map(|top| (0..width).step_by(tile).map(move |left| (top, left))) {
        let mut raw = vec![];
        for row in top..top + tile {
            let mut before = 0u16;
            for column in left..left + tile {
                let value = if row < height && column < width { pixels[row * width + column] } else { 0 };
                raw.extend(&value.wrapping_sub(before).to_le_bytes()[..bytes]);
                before = value;
            }
        }
        let mut deflate = libdeflater::Compressor::new(libdeflater::CompressionLvl::default());
        let mut packed = vec![0; deflate.zlib_compress_bound(raw.len())];
        let size = deflate.zlib_compress(&raw, &mut packed).unwrap();
        packed.truncate(size);
        tiles.push(packed);
    }
    let mut file = tiff_header(size, tile, bytes, &tiles.iter().map(Vec::len).collect::<Vec<_>>());
    for tile in tiles {
        file.extend([0; 8]);
        file.extend(tile);
    }
    file
}

/// The document of a target job, from which the Python tests start too.
pub fn document(name: &str) -> Value {
    let path = format!("{}/../nautilus-core/tests/plans/{name}.json", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// The `bands` of a `read_geotiff` that are the only samples of the images in the columns of their names.
pub fn bands<T: AsRef<str>>(names: &[T]) -> Value {
    names.iter().map(|name| json!({"name": name.as_ref(), "image": name.as_ref(), "sample": 1})).collect()
}

/// The plan of a run on one process.
pub fn plan(document: &Value, constants: &[Constant], files: &Files, instances: usize) -> Result<PhysicalPlan> {
    Ok(planner::plan(&Plan::from_json(&document.to_string())?, constants, files, instances)?.physical)
}

/// The deal of a run and the plan of each of its processes, which have these threads. `ranges` takes the number of the
/// parts and says who has which, if it is not to be left to the planner. Every process but the first gets the deal as it
/// is sent.
pub fn plans(
    document: &Value,
    constants: &[Constant],
    files: &Files,
    threads: &[usize],
    ranges: Option<&dyn Fn(u64) -> Vec<Range<u64>>>,
) -> (Deal, Vec<Planned>) {
    let plan = Plan::from_json(&document.to_string()).unwrap();
    let mut outline = Outline::open(&plan, constants, files).unwrap();
    let mut deal = outline.deal(threads).unwrap();
    if let Some(ranges) = ranges {
        deal.ranges = ranges(deal.parts.len() as u64);
    }
    let sent: Deal = serde_json::from_str(&serde_json::to_string(&deal).unwrap()).unwrap();
    let mut plans = vec![outline.plan(files, &deal, 0, threads[0]).unwrap()];
    for (process, threads) in threads.iter().enumerate().skip(1) {
        let outline = Outline::open_with(&plan, constants, files, &sent).unwrap();
        plans.push(outline.plan(files, &sent, process, *threads).unwrap());
    }
    (deal, plans)
}

/// The season as `benchmarks/targets/season` has it, but of invented tile sizes: images of 10,980 x 10,980 pixels of
/// which only the headers exist. `when` has the place of each scene in time: 13 follow each other in a month, 3 in a
/// week, so that weeks reach over the ends of months.
pub fn season(when: &[i64], files: &mut Files) -> Vec<Constant> {
    let scenes = when.len();
    let mut random = Random(7);
    let mut columns: Vec<(&str, Vec<String>)> = vec![("red", vec![]), ("nir", vec![])];
    for scene in 0..scenes {
        for (band, addresses) in &mut columns {
            let sizes: Vec<_> = (0..121).map(|_| 1000 * (1 + random.below(2_000) as usize)).collect();
            let address = format!("http://server/{scene}/{band}.tif");
            files.files.insert(address.clone(), tiff_header([10_980; 2], 1024, 2, &sizes));
            addresses.push(address);
        }
    }
    let months = when.iter().map(|when| format!("2023-{:02}", 5 + when / 13));
    let months: ArrayRef = Arc::new(StringArray::from_iter_values(months));
    let years: ArrayRef = Arc::new(Int64Array::from(vec![2023; scenes]));
    let weeks: ArrayRef = Arc::new(Int64Array::from_iter_values(when.iter().map(|when| 18 + when / 3)));
    let mut table = vec![("month", months), ("iso_year", years), ("iso_week", weeks)];
    for (band, addresses) in columns {
        table.push((band, Arc::new(StringArray::from(addresses))));
    }
    vec![Constant::Table(RecordBatch::try_from_iter(table).unwrap()), raster(6144, 6144)]
}

/// The season's document with a window of 2 x 2 blocks, and five scenes of two months that are not in the order of time.
pub fn small_season(files: &mut Files) -> (Value, Vec<Constant>) {
    let mut constants = season(&[10, 14, 12, 13, 15], files);
    constants[1] = raster(2048, 2048);
    let mut document = document("season");
    document["nodes"][0]["read_geotiff"]["window"] =
        json!({"row": 1024, "column": 1024, "height": 2048, "width": 2048});
    (document, constants)
}

/// Fields of about 100 x 300 pixels, of which one in nine is none.
pub fn raster(height: usize, width: usize) -> Constant {
    let cells: Vec<i32> =
        (0..height * width).map(|at| (at / width / 100 * 5 + at % width / 300) as i32 % 900).collect();
    Constant::Raster(Arc::new(Labels::new(&cells, [height, width], Some(0)).unwrap()))
}

/// Writes the metadata of a Zarr array, and its one chunk if there is one.
pub fn zarr(files: &mut Files, path: &str, shape: &[u64], chunk: &[u64], kind: &str, names: &[&str], cells: &[u8]) {
    let document = json!({
        "zarr_format": 3, "node_type": "array", "shape": shape, "data_type": kind,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": chunk}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0.0,
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "zstd", "configuration": {"level": 0, "checksum": false}},
        ],
        "attributes": {},
        "dimension_names": names,
    });
    files.files.insert(format!("{path}/zarr.json"), document.to_string().into_bytes());
    if !cells.is_empty() {
        files.files.insert(format!("{path}/c/0"), zstd::bulk::compress(cells, 0).unwrap());
    }
}

/// `temperature` over time, latitude and longitude, in chunks of `steps` whole time steps, with its coordinates.
pub fn weather(files: &mut Files, [times, rows, columns]: [u64; 3], steps: u64) {
    let names = ["time", "latitude", "longitude"];
    let (shape, chunk) = ([times, rows, columns], [steps, rows, columns]);
    zarr(files, "input.zarr/temperature", &shape, &chunk, "float32", &names, &[]);
    for (name, cells) in names.into_iter().zip(shape) {
        let values: Vec<u8> = (0..cells).flat_map(|at| (60.0 - at as f64 / 4.0).to_le_bytes()).collect();
        zarr(files, &format!("input.zarr/{name}"), &[cells], &[cells], "float64", &[name], &values);
    }
    let group = json!({"zarr_format": 3, "node_type": "group", "attributes": {}});
    files.files.insert("input.zarr/zarr.json".into(), group.to_string().into_bytes());
}

/// Two files of two row groups each. `value` lies before `key`, and `unused` is not needed by the job.
pub fn measurements(files: &mut Files) {
    measurements_in(files, 20);
}

/// The same rows, this many in a row group.
pub fn measurements_in(files: &mut Files, rows: usize) {
    for file in 0..2i64 {
        let keys: Vec<_> = (0..40).map(|row| (row * 7 + file) % 30 - 5).collect();
        let columns: Vec<(&str, ArrayRef)> = vec![
            ("unused", Arc::new(Int64Array::from(vec![0; 40]))),
            ("value", Arc::new(Float64Array::from(vec![0.25; 40]))),
            ("key", Arc::new(Int64Array::from(keys))),
        ];
        let table = RecordBatch::try_from_iter(columns).unwrap();
        let how = WriterProperties::builder().set_max_row_group_row_count(Some(rows)).build();
        let mut writer = ArrowWriter::try_new(vec![], table.schema(), Some(how)).unwrap();
        writer.write(&table).unwrap();
        files.files.insert(format!("input/{file}.parquet"), writer.into_inner().unwrap());
    }
}

/// What the planner decides, a line per split and per property of an output. Leaves out the sizes of state and buffers,
/// which other crates decide.
pub fn decisions(plan: &PhysicalPlan) -> String {
    let mut text = format!("read {}\n", plan.wanted.columns.join(", "));
    for (rank, split) in plan.splits.iter().enumerate() {
        let (item, blocks, reads) = (split.item, &split.blocks, split.reads.len());
        text +=
            &format!("{rank}: item {item}, blocks {blocks:?}, {reads} reads, {} bytes sent on\n", split.decoded_bytes);
    }
    for output in &plan.outputs {
        let spec = &output.reduction;
        text += &format!("{}\n", output.name);
        for (what, expr) in output
            .columns
            .filter
            .iter()
            .map(|f| ("filter", f))
            .chain(output.columns.columns.iter().map(|column| ("column", column)))
        {
            text += &format!("  {what} {}\n", serde_json::to_string(expr).unwrap());
        }
        text += &format!("  group of each item {:?}\n", spec.group_of_item);
        for (name, values) in &spec.group_keys {
            let values = arrow::compute::cast(values, &arrow::datatypes::DataType::Utf8).unwrap();
            let values: Vec<_> = arrow::array::AsArray::as_string::<i32>(&values).iter().flatten().collect();
            text += &format!("  key {name} = {}\n", values.join(", "));
        }
        for (name, key) in &spec.keys {
            text += &format!("  key {name} = {}\n", layout(key));
        }
        for of in &spec.aggregates {
            text += &format!("  {} = {:?} of {:?} as {}\n", of.name, of.function, of.column, of.result.name());
        }
        match &output.held {
            HeldBy::Scan { closes } => text += &format!("  held by the scan, closes at {closes:?}\n"),
            HeldBy::Owners { closes } => {
                for (block, closes) in closes.iter().enumerate() {
                    text += &format!("  held by the owner of block {block}, closes at {closes:?}\n");
                }
            }
        }
    }
    text
}

fn layout(key: &KeyLayout) -> String {
    match key {
        KeyLayout::Cell { dimension } => format!("place along dimension {dimension}"),
        KeyLayout::Axis { dimension, group, values } => {
            format!("axis {dimension} with groups {group:?} of {} values", values.len())
        }
        KeyLayout::Raster(labels) => format!("{labels:?}"),
        KeyLayout::Range { column, low, len, value_type } => {
            format!("column {column} from {low} on, {len} values of {}", value_type.name())
        }
        KeyLayout::Hashed { column, value_type, buckets, most } => {
            format!("column {column} of {}, hashed into {buckets} buckets of at most {most} values", value_type.name())
        }
    }
}
