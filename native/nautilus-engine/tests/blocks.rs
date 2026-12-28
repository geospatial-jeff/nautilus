//! The blocks of random datasets, and the bytes that each one reads, against a search through every cell.

mod common;

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use arrow::array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use common::{Files, Random, plan, tiff_header, tile_ranges, zarr};
use nautilus_core::plan::Constant;
use serde_json::json;

struct Band {
    /// Pixels of the grid that one pixel of this band covers, along both dimensions.
    repeat: usize,
    /// Of this band: rows and columns of the image, pixels along a tile.
    size: [usize; 2],
    tile: usize,
    /// Per item the bytes of each tile.
    tiles: Vec<Vec<Range<u64>>>,
}

/// Where blocks begin among `cells` cells from `first` on: at the first cell, and wherever every band begins a tile.
/// Fails if a band begins a tile anywhere else, because then a tile would lie in two blocks.
fn search(first: usize, cells: usize, bands: &[Band]) -> Vec<u64> {
    let mut starts = vec![0];
    for cell in 1..cells {
        let begins = |band: &Band| {
            let (before, here) = ((first + cell - 1) / band.repeat, (first + cell) / band.repeat);
            before / band.tile != here / band.tile
        };
        let count = bands.iter().filter(|band| begins(band)).count();
        assert!(count == 0 || count == bands.len(), "the test makes only bands that line up");
        if count > 0 {
            starts.push(cell as u64);
        }
    }
    starts.push(cells as u64);
    starts
}

#[test]
fn of_images_with_bands_of_several_resolutions() {
    let mut random = Random(3);
    for case in 0..200 {
        let mut files = Files::default();
        let coarsest = random.one_of(&[1, 2, 4]);
        let tile = 16 * coarsest * (1 + random.below(3) as usize);
        let image = [0; 2].map(|_| coarsest * (1 + random.below(300 / coarsest as u64) as usize));
        let [(row, height), (column, width)] = image.map(|side| {
            let first = random.below(side as u64) as usize;
            (first, 1 + random.below((side - first) as u64) as usize)
        });
        let items = 1 + random.below(3) as usize;
        let mut bands = vec![];
        let names: Vec<_> = (0..1 + random.below(3)).map(|band| format!("band{band}")).collect();
        let mut table: Vec<(&str, ArrayRef)> = vec![("group", Arc::new(Int64Array::from(vec![1; items])))];
        for (at, name) in names.iter().enumerate() {
            let repeat = if at == 0 { 1 } else { random.one_of(&[1, coarsest]) };
            let mut band = Band { repeat, size: image.map(|side| side / repeat), tile: tile / repeat, tiles: vec![] };
            let count = band.size.map(|side| side.div_ceil(band.tile)).iter().product();
            for item in 0..items {
                let sizes: Vec<_> = (0..count).map(|_| 1 + random.below(20_000) as usize).collect();
                files.files.insert(format!("{item}/{name}"), tiff_header(band.size, band.tile, 1, &sizes));
                band.tiles.push(tile_ranges(count, &sizes));
            }
            bands.push(band);
            table
                .push((name, Arc::new(StringArray::from_iter_values((0..items).map(|item| format!("{item}/{name}"))))));
        }
        let every = names
            .iter()
            .enumerate()
            .map(|(at, name)| json!({"name": format!("n{at}"), "function": "count", "value": {"column": name}}));
        let document = json!({
            "version": 1,
            "nodes": [
                {"read_cog": {"items": 0, "bands": names, "align_to": "band0",
                    "window": {"row": row, "column": column, "height": height, "width": width}}},
                {"group_by": {"input": 0, "keys": ["group"], "aggregates": every.collect::<Vec<_>>()}}
            ],
            "outputs": [{"input": 1, "sink": "collect"}]
        });
        let constants = [Constant::Table(RecordBatch::try_from_iter(table).unwrap())];
        let found = plan(&document, &constants, &files, 4).unwrap();

        let grid = found.source.grid();
        let expected = [search(row, height, &bands), search(column, width, &bands)];
        let starts: Vec<_> = grid.axes.iter().map(|axis| axis.starts.clone()).collect();
        assert_eq!(starts, expected, "case {case}: {image:?} from {row}, {column}");

        // The tiles that hold any cell of a block, found by looking at every cell of its first row and column.
        let across = expected[1].len() - 1;
        let mut left: BTreeMap<_, _> = BTreeMap::new();
        for item in 0..items {
            for block in 0..(expected[0].len() - 1) * across {
                let [rows, columns] =
                    [(0, block / across, row), (1, block % across, column)].map(|(axis, at, first)| {
                        first + expected[axis][at] as usize..first + expected[axis][at + 1] as usize
                    });
                let tiles = bands.iter().map(|band| {
                    let of = |cells: &Range<usize>| {
                        let mut tiles: Vec<_> = cells.clone().map(|cell| cell / band.repeat / band.tile).collect();
                        tiles.dedup();
                        assert_eq!(tiles.len(), 1, "a block lies in one tile of each band");
                        tiles[0]
                    };
                    band.tiles[item][of(&rows) * band.size[1].div_ceil(band.tile) + of(&columns)].clone()
                });
                left.insert((item as u32, block as u32), tiles.collect::<Vec<_>>());
            }
        }
        for split in &found.splits {
            for (at, &block) in split.blocks.iter().enumerate() {
                let reads = split.reads[split.reads_of(at)].iter().map(|read| read.range.clone().unwrap());
                assert_eq!(left.remove(&(split.item, block)), Some(reads.collect()), "case {case}, block {block}");
            }
        }
        assert!(left.is_empty(), "case {case}: blocks that no split reads: {left:?}");
    }
}

#[test]
fn of_zarr_arrays() {
    let mut random = Random(4);
    for case in 0..100 {
        let mut files = Files::default();
        let shape = [0; 3].map(|_| 1 + random.below(60));
        let chunk = shape.map(|cells| 1 + random.below(cells));
        let names = ["time", "y", "x"];
        zarr(&mut files, "input.zarr/a", &shape, &chunk, "float32", &names, &[]);
        zarr(&mut files, "input.zarr/b", &shape, &chunk, "int16", &names, &[]);
        let group = json!({"zarr_format": 3, "node_type": "group", "attributes": {}});
        files.files.insert("input.zarr/zarr.json".into(), group.to_string().into_bytes());
        let value = |name: &str| json!({"name": name, "function": "sum", "value": {"column": name}});
        let document = json!({
            "version": 1,
            "nodes": [
                {"read_zarr": {"path": "input.zarr"}},
                {"group_by": {"input": 0, "keys": ["y", "x"], "aggregates": [value("a"), value("b")]}}
            ],
            "outputs": [{"input": 1, "sink": {"write_zarr": {"path": "out.zarr"}}}]
        });
        let found = plan(&document, &[], &files, 4).unwrap();
        for ((axis, cells), chunk) in found.source.grid().axes.iter().zip(shape).zip(chunk) {
            let mut expected: Vec<_> =
                (0..cells).filter(|cell| *cell == 0 || (cell - 1) / chunk != cell / chunk).collect();
            expected.push(cells);
            assert_eq!(axis.starts, expected, "case {case}: {shape:?} in chunks of {chunk}");
        }
        // Every chunk of both arrays once.
        let mut read: Vec<_> =
            found.splits.iter().flat_map(|split| &split.reads).map(|r| r.object.to_string()).collect();
        read.sort();
        let [times, rows, columns] = [0, 1, 2].map(|axis| shape[axis].div_ceil(chunk[axis]));
        let mut expected = vec![];
        for name in ["a", "b"] {
            for at in 0..times * rows * columns {
                let (time, row, column) = (at / rows / columns, at / columns % rows, at % columns);
                expected.push(format!("input.zarr/{name}/c/{time}/{row}/{column}"));
            }
        }
        expected.sort();
        assert_eq!(read, expected, "case {case}");
    }
}
