//! The decoder against the loop of the probe that this engine was designed after: read the file of a chunk and
//! decompress it into one buffer. `cargo bench -p nautilus-zarr` fails if the decoder takes more than 1.1 times the
//! thread time.
//!
//! The array is the one of `benchmarks/targets/zarr`: hourly temperatures, a gradient over latitude plus noise in
//! hundredths.

mod common;

use std::hint::black_box;
use std::path::Path;

use bytes::Bytes;
use common::{compare, fetch};
use nautilus_core::{Fetch, ReadRange, Result, Source, Wanted};
use nautilus_zarr::Group;
use serde_json::json;

const SHAPE: [usize; 3] = [24, 721, 1440];
const CELLS: usize = SHAPE[1] * SHAPE[2];

struct Disk;

impl Fetch for Disk {
    fn read(&self, reads: &[ReadRange]) -> Result<Vec<Bytes>> {
        Ok(reads.iter().map(|read| std::fs::read(&*read.object).map(Bytes::from).unwrap_or_default()).collect())
    }
    fn list(&self, _: &str) -> Result<Vec<(String, u64)>> {
        Ok(vec![])
    }
}

/// Writes the array as zarr-python does by default: zstd at its default level, no `_FillValue`.
fn write(folder: &Path) {
    let document = json!({
        "zarr_format": 3, "node_type": "array", "shape": SHAPE, "data_type": "float32", "fill_value": 0.0,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, SHAPE[1], SHAPE[2]]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "zstd"}],
        "attributes": {}, "dimension_names": ["time", "latitude", "longitude"],
    });
    let mut random = 1u64;
    for time in 0..SHAPE[0] {
        let cell = |at: usize| {
            random = random.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let latitude = 90.0 - (at / SHAPE[2]) as f64 / 4.0;
            let noise = ((random >> 33) % 600) as f64 - 300.0;
            (273.15 + 30.0 * latitude.to_radians().cos() + noise / 100.0) as f32
        };
        let cells: Vec<u8> = (0..CELLS).map(cell).flat_map(f32::to_le_bytes).collect();
        let chunk = folder.join(format!("t/c/{time}/0"));
        std::fs::create_dir_all(&chunk).unwrap();
        std::fs::write(chunk.join("0"), zstd::bulk::compress(&cells, 0).unwrap()).unwrap();
    }
    std::fs::write(folder.join("t/zarr.json"), document.to_string()).unwrap();
}

fn main() {
    let folder = tempfile::tempdir().unwrap();
    write(folder.path());
    let wanted = Wanted { columns: vec!["t".into()] };
    let group = Group::open(&Disk, &folder.path().display().to_string(), &wanted.columns).unwrap();
    let (splits, mut decoder) =
        (group.splits(&wanted, &group.outline(&wanted).unwrap()).unwrap(), group.decoder(&wanted).unwrap());
    let ours = |piece: usize| {
        let mut each = |chunk: &nautilus_core::Chunk<'_>| {
            black_box(&chunk.columns[0].values);
            Ok(())
        };
        decoder.decode(&splits[piece], 0, &fetch(&splits[piece]), &mut each).unwrap();
    };
    let (mut zstd, mut cells) = (zstd::bulk::Decompressor::new().unwrap(), vec![0u8; CELLS * 4]);
    let the_loop = |piece: usize| {
        let bytes = std::fs::read(folder.path().join(format!("t/c/{piece}/0/0"))).unwrap();
        assert_eq!(zstd.decompress_to_buffer(&bytes, &mut cells[..]).unwrap(), CELLS * 4);
        black_box(&cells);
    };
    compare(splits.len(), SHAPE.iter().product(), 1.1, ours, the_loop);
}
