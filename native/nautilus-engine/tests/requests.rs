//! What a plan reads: only the tiles that the window touches, in few requests, and once for all outputs.

mod common;

use std::sync::Arc;

use arrow::array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use common::{Files, document, plan, registry, season, tiff_header, tile_ranges, weather};
use nautilus_core::physical::PhysicalPlan;
use nautilus_core::plan::{Constant, Literal};
use nautilus_engine::{Options, run};
use nautilus_store::requests;
use serde_json::json;

fn requests_of(plan: &PhysicalPlan) -> usize {
    plan.splits.iter().map(|split| requests(&split.reads)).sum()
}

#[test]
fn a_window_that_touches_4_of_1024_tiles_reads_4() {
    let (tile, sizes) = (64, vec![1000; 1024]);
    let mut files = Files::default();
    files.files.insert("http://server/a.tif".into(), tiff_header([32 * tile; 2], tile, 2, &sizes));
    let table: Vec<(&str, ArrayRef)> = vec![
        ("day", Arc::new(Int64Array::from(vec![1]))),
        ("a", Arc::new(StringArray::from(vec!["http://server/a.tif"]))),
    ];
    let constants = [Constant::Table(RecordBatch::try_from_iter(table).unwrap())];
    // Two cells on each side of the corner between the tiles 5 and 6 along both dimensions.
    let window = json!({"row": 6 * tile - 2, "column": 6 * tile - 2, "height": 4, "width": 4});
    let document = json!({
        "version": 1,
        "nodes": [
            {"read_cog": {"items": 0, "bands": ["a"], "window": window, "align_to": "a"}},
            {"group_by": {"input": 0, "keys": ["day"], "aggregates": [
                {"name": "mean", "function": "mean", "value": {"column": "a"}}]}}
        ],
        "outputs": [{"input": 1, "sink": "collect"}]
    });
    let found = plan(&document, &constants, &files, 8).unwrap();
    let read: Vec<_> = found.splits.iter().flat_map(|split| &split.reads).map(|r| r.range.clone().unwrap()).collect();
    let tiles = tile_ranges(1024, &sizes);
    let expected = [5 * 32 + 5, 5 * 32 + 6, 6 * 32 + 5, 6 * 32 + 6].map(|at: usize| tiles[at].clone());
    assert_eq!(read, expected);
    assert_eq!(requests_of(&found), 2, "neighbours in a row of tiles are one request");
}

#[test]
fn the_season_needs_at_most_1600_requests() {
    let mut files = Files::default();
    let constants = season(&(0..64).collect::<Vec<_>>(), &mut files);
    let found = plan(&document("season"), &constants, &files, 12).unwrap();
    let headers = files.reads.lock().unwrap().len();
    // One per image, and one per image and row of blocks.
    assert_eq!((headers, requests_of(&found)), (64 * 3, 64 * 3 * 6));
    assert!(headers + requests_of(&found) <= 1600);
}

#[test]
fn both_outputs_of_the_season_share_one_scan() {
    let mut files = Files::default();
    let constants = season(&(0..13).collect::<Vec<_>>(), &mut files);
    let both = document("season");
    let mut one = both.clone();
    one["outputs"].as_array_mut().unwrap().truncate(1);
    let (both, one) = [both, one].map(|document| plan(&document, &constants, &files, 12).unwrap()).into();
    assert_eq!((both.outputs.len(), one.outputs.len()), (2, 1));
    assert_eq!(both.splits, one.splits, "the second output reads nothing more");
    assert_eq!(both.outputs[0].columns, both.outputs[1].columns, "and computes nothing more");
}

/// Scenes of no month add to no group. If there is no other scene, the run reads nothing and the table has no rows.
#[test]
fn items_whose_key_is_missing_are_not_read() {
    let mut files = Files::default();
    files.files.insert("http://server/a.tif".into(), tiff_header([64; 2], 64, 2, &[1000]));
    let window = json!({"row": 0, "column": 0, "height": 64, "width": 64});
    let document = json!({
        "version": 1,
        "nodes": [
            {"read_cog": {"items": 0, "bands": ["a"], "window": window, "align_to": "a"}},
            {"group_by": {"input": 0, "keys": ["month"], "aggregates": [
                {"name": "mean", "function": "mean", "value": {"column": "a"}}]}}
        ],
        "outputs": [{"input": 1, "sink": "collect"}]
    });
    let scenes = |address: &str, months: Vec<Option<&str>>| {
        let addresses: ArrayRef = Arc::new(StringArray::from(vec![address; months.len()]));
        let table: Vec<(&str, ArrayRef)> = vec![("month", Arc::new(StringArray::from(months))), ("a", addresses)];
        [Constant::Table(RecordBatch::try_from_iter(table).unwrap())]
    };
    let some = scenes("http://server/a.tif", vec![None, Some("2023-05"), None, Some("2023-06")]);
    let found = plan(&document, &some, &files, 4).unwrap();
    assert_eq!(found.splits.iter().map(|split| split.item).collect::<Vec<_>>(), [1, 3]);

    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("a.tif");
    std::fs::write(&path, &files.files["http://server/a.tif"]).unwrap();
    let none = scenes(path.to_str().unwrap(), vec![None, None]);
    let options = Options { threads: Some(2), memory: None };
    let tables = run(&document.to_string(), &none, options, &registry(), &mut || false).unwrap();
    assert_eq!(tables[0].as_ref().unwrap().num_rows(), 0);
}

/// The user may write the same input twice, also with a `missing` that does not equal itself.
#[test]
fn an_input_that_is_written_twice_is_read_once() {
    let mut files = Files::default();
    weather(&mut files, [3, 4, 8], 1);
    // Python writes NaN as a text, because JSON has no such number.
    let missing = serde_json::to_value(Literal::Float(f64::NAN)).unwrap();
    let mut document = document("zarr");
    document["nodes"][0]["read_zarr"]["missing"] = missing;
    let (nodes, outputs) = (document["nodes"].as_array().unwrap().clone(), document["outputs"][0].clone());
    let one = plan(&document, &[], &files, 4).unwrap();
    let mut second = nodes[1].clone();
    second["group_by"]["input"] = json!(2);
    document["nodes"] = json!([nodes[0], nodes[1], nodes[0], second]);
    document["outputs"] = json!([outputs, {"input": 3, "sink": "collect"}]);
    let both = plan(&document, &[], &files, 4).unwrap();
    assert_eq!((both.outputs.len(), &both.splits), (2, &one.splits));
}

#[test]
fn a_split_never_grows_beyond_what_a_thread_should_hold() {
    let mut files = Files::default();
    // A row of 100 tiles, of which 8 cost 64 MiB or a little less.
    let (tile, sizes) = (1024, vec![6_000_000; 100]);
    files.files.insert("http://server/a.tif".into(), tiff_header([tile, 100 * tile], tile, 2, &sizes));
    let table: Vec<(&str, ArrayRef)> = vec![("a", Arc::new(StringArray::from(vec!["http://server/a.tif"])))];
    let constants = [Constant::Table(RecordBatch::try_from_iter(table).unwrap())];
    let document = json!({
        "version": 1,
        "nodes": [
            {"read_cog": {"items": 0, "bands": ["a"], "align_to": "a",
                "window": {"row": 0, "column": 0, "height": tile, "width": 100 * tile}}},
            {"group_by": {"input": 0, "keys": ["y", "x"], "aggregates": [
                {"name": "most", "function": "max", "value": {"column": "a"}}]}}
        ],
        "outputs": [{"input": 1, "sink": {"write_zarr": {"path": "out.zarr"}}}]
    });
    let found = plan(&document, &constants, &files, 8).unwrap();
    assert!(found.splits.iter().all(|split| split.cost() <= 64 << 20));
    let blocks: Vec<_> = found.splits.iter().flat_map(|split| split.blocks.clone()).collect();
    assert_eq!(blocks, (0..100).collect::<Vec<_>>());
    assert!(found.splits.len() < 20, "and still joins: {} splits", found.splits.len());
}
