//! What the planner refuses, through the call that Python uses. The input files end after their headers and footers, so
//! that a run which read a cell would fail with another message, and no refused run may leave anything in its folder.

mod common;

use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow::array::{ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray};
use common::{Files, registry, tiff_header, zarr};
use nautilus_core::plan::Constant;
use nautilus_core::{Error, ErrorKind};
use nautilus_engine::{Options, explain_with_cancel, run};
use parquet::arrow::ArrowWriter;
use serde_json::{Value, json};

/// Cells of an image and of a tile of the band `red`.
const IMAGE: usize = 256;
const TILE: usize = 64;

struct Inputs {
    folder: tempfile::TempDir,
    constants: Vec<Constant>,
}

impl Inputs {
    fn new() -> Inputs {
        let folder = tempfile::tempdir().unwrap();
        let at = |name: &str| folder.path().join(name).to_str().unwrap().to_string();
        let tiles = [1000; (IMAGE / TILE) * (IMAGE / TILE)];
        fs::write(at("red.tif"), tiff_header([IMAGE; 2], TILE, 2, &tiles)).unwrap();
        fs::write(at("coarse.tif"), tiff_header([IMAGE / 2; 2], TILE / 2, 1, &tiles)).unwrap();
        fs::write(at("odd.tif"), tiff_header([100; 2], TILE, 1, &[1000; 4])).unwrap();

        let table: Vec<(&str, ArrayRef)> = vec![
            ("month", Arc::new(StringArray::from(vec![Some("2023-05"), None]))),
            ("year", Arc::new(Int64Array::from(vec![2023, 2023]))),
            ("red", Arc::new(StringArray::from(vec![at("red.tif"); 2]))),
            ("coarse", Arc::new(StringArray::from(vec![at("coarse.tif"); 2]))),
            ("odd", Arc::new(StringArray::from(vec![at("odd.tif"); 2]))),
        ];
        let table = Constant::Table(RecordBatch::try_from_iter(table).unwrap());

        let columns: Vec<(&str, ArrayRef)> = vec![
            ("wide", Arc::new(Int64Array::from(vec![0, 10_000_000]))),
            ("narrow", Arc::new(Int64Array::from(vec![0, 7]))),
            ("text", Arc::new(StringArray::from(vec!["a", "b"]))),
            ("value", Arc::new(Float64Array::from(vec![0.5, 1.5]))),
        ];
        let rows = RecordBatch::try_from_iter(columns).unwrap();
        let mut writer = ArrowWriter::try_new(vec![], rows.schema(), None).unwrap();
        writer.write(&rows).unwrap();
        let mut file = writer.into_inner().unwrap();
        // Everything between the first four bytes and the footer is made unreadable.
        let footer = u32::from_le_bytes(file[file.len() - 8..][..4].try_into().unwrap()) as usize + 8;
        let data = 4..file.len() - footer;
        file[data].fill(0xff);
        fs::write(at("rows.parquet"), file).unwrap();

        let mut arrays = Files::default();
        zarr(&mut arrays, "grid.zarr/a", &[4, 8], &[2, 4], "float32", &["y", "x"], &[]);
        zarr(&mut arrays, "grid.zarr/b", &[4, 8], &[2, 3], "float32", &["y", "x"], &[]);
        let group = json!({"zarr_format": 3, "node_type": "group", "attributes": {}});
        arrays.files.insert("grid.zarr/zarr.json".into(), group.to_string().into_bytes());
        for (name, bytes) in arrays.files {
            fs::create_dir_all(Path::new(&at(&name)).parent().unwrap()).unwrap();
            fs::write(at(&name), bytes).unwrap();
        }
        fs::create_dir(at("out")).unwrap();
        Inputs { folder, constants: vec![table, common::raster(TILE, TILE), common::raster(TILE, 2 * TILE)] }
    }

    fn at(&self, name: &str) -> String {
        self.folder.path().join(name).to_str().unwrap().into()
    }

    fn images(&self, bands: &[&str], [row, column, height, width]: [usize; 4]) -> Value {
        let window = json!({"row": row, "column": column, "height": height, "width": width});
        json!({"read_geotiff": {"items": 0, "bands": common::bands(bands), "window": window}})
    }

    fn rows(&self) -> Value {
        json!({"read_parquet": {"path": self.at("rows.parquet")}})
    }

    fn arrays(&self) -> Value {
        json!({"read_zarr": {"path": self.at("grid.zarr")}})
    }

    fn parquet(&self, input: usize) -> Value {
        json!({"input": input, "sink": {"write_parquet": {"path": self.at("out/table.parquet")}}})
    }

    fn zarr(&self, input: usize) -> Value {
        json!({"input": input, "sink": {"write_zarr": {"path": self.at("out/array.zarr")}}})
    }

    /// The error of a run, after which nothing may be there that was not there before.
    fn refused(&self, nodes: Vec<Value>, outputs: Vec<Value>, memory: Option<u64>) -> Error {
        let document = json!({"version": 2, "nodes": nodes, "outputs": outputs}).to_string();
        let options = Options { threads: Some(2), memory, cache: None };
        let error =
            run(&document, &self.constants, options, &registry(), &mut || false).expect_err("the planner refuses this");
        println!("{:?}: {}", error.kind, error.message);
        assert_eq!(fs::read_dir(self.at("out")).unwrap().count(), 0, "{}: left something", error.message);
        error
    }
}

/// What is wrong, the nodes and the outputs of the plan, and the kind of the error with parts of its message.
type Case = (&'static str, Vec<Value>, Vec<Value>, ErrorKind, &'static [&'static str]);

/// A window of one block, and one of two blocks side by side.
const ONE: [usize; 4] = [0, 0, TILE, TILE];
const TWO: [usize; 4] = [0, 0, TILE, 2 * TILE];

fn explain(document: &str, constants: &[Constant], options: Options) -> nautilus_core::Result<String> {
    explain_with_cancel(document, constants, options, &mut || false)
}

fn count(input: usize, keys: &[&str]) -> Value {
    json!({"group_by": {"input": input, "keys": keys, "aggregates": [{"name": "n", "function": "count"}]}})
}

fn mean(input: usize, keys: &[&str], value: Value) -> Value {
    let aggregates = json!([{"name": "mean", "function": "mean", "value": value}]);
    json!({"group_by": {"input": input, "keys": keys, "aggregates": aggregates}})
}

fn collect(input: usize) -> Value {
    json!({"input": input, "sink": "collect"})
}

#[test]
fn every_refusal_names_what_is_wrong() {
    use ErrorKind::{Invalid, Unsupported};
    let inputs = Inputs::new();
    let red = || json!({"column": "red"});
    let plus_one = |name: &str| json!({"binary": {"op": "add", "left": {"column": name}, "right": {"literal": 1}}});
    let select =
        |columns: Value, rasters: Value| json!({"select": {"input": 0, "columns": columns, "rasters": rasters}});
    let field = |constant: usize| json!([{"name": "field", "constant": constant}]);
    let images = |bands: &[&str], window| inputs.images(bands, window);
    let to = |path: &str| json!({"input": 1, "sink": {"write_parquet": {"path": path}}});

    let cases: Vec<Case> = vec![
        // Keys.
        (
            "a wide range",
            vec![inputs.rows(), count(0, &["wide"])],
            vec![collect(1)],
            Unsupported,
            &["group_by: ", "key wide", "0 to 10000000", "4194304"],
        ),
        (
            "a computed key",
            vec![
                inputs.rows(),
                select(json!([{"name": "next", "value": plus_one("narrow")}]), json!([])),
                count(1, &["next"]),
            ],
            vec![collect(2)],
            Unsupported,
            &["group_by: ", "key next of type int64", "computed"],
        ),
        (
            "text that varies by row",
            vec![inputs.rows(), count(0, &["text"])],
            vec![collect(1)],
            Unsupported,
            &["group_by: ", "text", "Utf8"],
        ),
        (
            "a float",
            vec![inputs.rows(), count(0, &["value"])],
            vec![collect(1)],
            Unsupported,
            &["group_by: ", "key value of type float64", "integer"],
        ),
        (
            "one of two dimensions",
            vec![images(&["red"], ONE), mean(0, &["y"], red())],
            vec![inputs.zarr(1)],
            Unsupported,
            &["group_by: ", "y, x"],
        ),
        (
            "a missing key of an item that the other output needs",
            vec![images(&["red"], ONE), count(0, &["month"]), count(0, &["year"])],
            vec![collect(1), collect(2)],
            Unsupported,
            &["group_by: ", "month"],
        ),
        // Names and types.
        (
            "an unknown name",
            vec![images(&["red"], ONE), mean(0, &["year"], json!({"column": "nir"}))],
            vec![collect(1)],
            Invalid,
            &["group_by: ", "no column nir", "red"],
        ),
        (
            "an unknown name over Zarr",
            vec![inputs.arrays(), count(0, &["latitud"])],
            vec![collect(1)],
            Invalid,
            // Also the names that the plan does not use.
            &["group_by: ", "no column latitud", "a, b, y, x"],
        ),
        (
            "a raster in an expression",
            vec![images(&["red"], ONE), select(json!([]), field(1)), mean(1, &["field"], plus_one("field"))],
            vec![collect(2)],
            Unsupported,
            &["field is a raster"],
        ),
        (
            "a raster of another size",
            vec![
                images(&["red"], ONE),
                select(json!([{"name": "red", "value": red()}]), field(2)),
                mean(1, &["field"], red()),
            ],
            vec![collect(2)],
            Invalid,
            &["select: ", "field", "64 x 128", "64 x 64"],
        ),
        (
            "a condition that is a number",
            vec![images(&["red"], ONE), json!({"filter": {"input": 0, "condition": red()}}), count(1, &["year"])],
            vec![collect(2)],
            Invalid,
            &["filter: ", "bool", "uint16"],
        ),
        (
            "two columns of one name",
            vec![
                images(&["red"], ONE),
                json!({"group_by": {"input": 0, "keys": ["year"], "aggregates": [
                {"name": "year", "function": "count"}]}}),
            ],
            vec![collect(1)],
            Invalid,
            &["group_by: ", "two columns year"],
        ),
        // Blocks.
        (
            "bands whose grids do not fit",
            vec![images(&["red", "odd"], ONE), count(0, &["year"])],
            vec![collect(1)],
            Unsupported,
            &["read_geotiff: ", "odd.tif: 100 x 100 pixels", "256 x 256 in ", "red.tif"],
        ),
        (
            "arrays whose chunks do not fit",
            vec![
                inputs.arrays(),
                json!({"group_by": {"input": 0, "keys": ["y", "x"], "aggregates": [
                {"name": "a", "function": "max", "value": {"column": "a"}},
                {"name": "b", "function": "max", "value": {"column": "b"}}]}}),
            ],
            vec![inputs.zarr(1)],
            Unsupported,
            &["read_zarr: "],
        ),
        (
            "a window beyond the image",
            vec![images(&["red"], [0, 0, 300, 10]), count(0, &["year"])],
            vec![collect(1)],
            Invalid,
            &["read_geotiff: ", "300", "256 x 256"],
        ),
        (
            "an array from a window that begins inside a block",
            vec![images(&["red"], [TILE, 70, TILE, 2 * TILE]), mean(0, &["year", "y", "x"], red())],
            vec![inputs.zarr(1)],
            Unsupported,
            &["write_zarr: ", "row 64, column 70", "64 x 64", "nearest corner", "row 64, column 64"],
        ),
        // Results.
        (
            "a value per cell to Python",
            vec![images(&["red"], TWO), mean(0, &["y", "x"], red())],
            vec![collect(1)],
            Unsupported,
            &["collect: ", "y, x", "write_zarr"],
        ),
        (
            "a value per cell to a table",
            vec![images(&["red"], TWO), mean(0, &["y", "x"], red())],
            vec![inputs.parquet(1)],
            Unsupported,
            &["write_parquet: ", "y, x", "write_zarr"],
        ),
        (
            "a table to an array",
            vec![images(&["red"], ONE), mean(0, &["year"], red())],
            vec![inputs.zarr(1)],
            Invalid,
            &["write_zarr: ", "table", "y, x", "write_parquet"],
        ),
        ("rows without a group_by", vec![inputs.rows()], vec![inputs.parquet(0)], Unsupported, &["group_by"]),
        (
            "a group_by of a group_by",
            vec![inputs.rows(), count(0, &["narrow"]), count(1, &["n"])],
            vec![collect(2)],
            Unsupported,
            &["the result of group_by"],
        ),
        // Runs.
        (
            "two inputs",
            vec![inputs.rows(), inputs.arrays(), count(0, &["narrow"]), count(1, &["y"])],
            vec![collect(2), collect(3)],
            Unsupported,
            &["different inputs"],
        ),
        (
            "two outputs to one file",
            vec![inputs.rows(), count(0, &["narrow"])],
            vec![inputs.parquet(1), inputs.parquet(1)],
            Invalid,
            &["two outputs", "out/table.parquet"],
        ),
        (
            "two outputs to one file, by two paths",
            vec![inputs.rows(), count(0, &["narrow"])],
            vec![to("table.parquet"), to(std::env::current_dir().unwrap().join("table.parquet").to_str().unwrap())],
            Invalid,
            &["two outputs", "/table.parquet"],
        ),
    ];
    for (name, nodes, outputs, kind, parts) in cases {
        let error = inputs.refused(nodes, outputs, None);
        assert_eq!(error.kind, kind, "{name}: {}", error.message);
        for part in parts {
            assert!(error.message.contains(part), "{name}: no {part:?} in {:?}", error.message);
        }
    }
}

/// The limit is checked last, with the sizes of everything that is known by then.
#[test]
fn a_limit_that_is_too_small_is_refused_with_the_sizes() {
    let inputs = Inputs::new();
    let nodes = || vec![inputs.images(&["red"], TWO), mean(0, &["y", "x"], json!({"column": "red"}))];
    let error = inputs.refused(nodes(), vec![inputs.zarr(1)], Some(1_000_000));
    assert_eq!(error.kind, ErrorKind::Memory);
    for part in ["the limit is 1.0 MB", "at least", "process", "buffers", "state open", "array.zarr", "one split"] {
        assert!(error.message.contains(part), "no {part:?} in {:?}", error.message);
    }

    // `explain` answers the same question and refuses nothing.
    let document = json!({"version": 2, "nodes": nodes(), "outputs": [inputs.zarr(1)]}).to_string();
    let options = Options { threads: Some(2), memory: Some(1_000_000), cache: None };
    let text = explain(&document, &inputs.constants, options).unwrap();
    assert!(text.contains("of the limit of 1.0 MB"), "{text}");
    assert_eq!(fs::read_dir(inputs.at("out")).unwrap().count(), 0);
}

/// Whether an array can be written depends on the window's first cell alone, and the message names one from which it can.
#[test]
fn a_window_inside_a_block_is_refused_only_for_arrays() {
    let mut inputs = Inputs::new();
    inputs.constants.truncate(1);
    let explained = |window, keys: &[&str], output: Value| {
        let nodes = vec![inputs.images(&["red"], window), mean(0, keys, json!({"column": "red"}))];
        let document = json!({"version": 2, "nodes": nodes, "outputs": [output]}).to_string();
        explain(&document, &inputs.constants, Options { threads: Some(2), ..Options::default() })
    };
    assert!(explained([30, 70, TILE, TILE], &["year"], collect(1)).is_ok());
    for ([row, column, height, width], [near_row, near_column]) in [
        ([30, 70, TILE, TILE], [0, 64]),
        ([40, 100, TILE, TILE], [64, 128]),
        ([128, 1, 1, 1], [128, 0]),
        ([64, 250, 100, 6], [64, 192]),
    ] {
        let array = |from: [usize; 2]| explained([from[0], from[1], height, width], &["y", "x"], inputs.zarr(1));
        let error = array([row, column]).unwrap_err();
        assert!(error.message.contains(&format!("is row {near_row}, column {near_column}.")), "{}", error.message);
        assert!(array([near_row, near_column]).is_ok());
    }
}

/// A server that takes connections and never answers.
#[test]
fn planning_can_be_cancelled_while_a_server_is_silent() {
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("http://{}/red.tif", server.local_addr().unwrap());
    let silent = std::thread::spawn(move || {
        let (mut connection, _) = server.accept().unwrap();
        // Until the client goes away.
        while connection.read(&mut [0; 1024]).is_ok_and(|read| read > 0) {}
        let _ = connection.flush();
    });
    let table: Vec<(&str, ArrayRef)> = vec![("red", Arc::new(StringArray::from(vec![address])))];
    let constants = [Constant::Table(RecordBatch::try_from_iter(table).unwrap())];
    let window = json!({"row": 0, "column": 0, "height": 1, "width": 1});
    let nodes = json!([
        {"read_geotiff": {"items": 0, "bands": common::bands(&["red"]), "window": window}}, count(0, &[])
    ]);
    let document = json!({"version": 2, "nodes": nodes, "outputs": [collect(1)]}).to_string();
    let (start, mut asked) = (Instant::now(), 0);
    let mut cancel = || {
        asked += 1;
        asked == 3
    };
    let options = Options { threads: Some(1), ..Options::default() };
    let error = explain_with_cancel(&document, &constants, options, &mut cancel).unwrap_err();
    assert_eq!((error.kind, asked), (ErrorKind::Cancelled, 3), "{}", error.message);
    assert!(start.elapsed() < Duration::from_secs(5), "{:?}", start.elapsed());
    silent.join().unwrap();
}
