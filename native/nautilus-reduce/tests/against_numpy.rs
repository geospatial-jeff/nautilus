//! Random reductions, folded in parts and merged, against numpy and pyarrow. `against_numpy.py` compares.

mod common;

use std::fmt::Write;
use std::process::Command;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray};
use arrow::compute::cast;
use arrow::datatypes::DataType;
use common::{Case, Random};
use nautilus_core::physical::{Function, KeyLayout};
use nautilus_core::telemetry::{EventLog, StoreRecorder, Tier};
use nautilus_core::{Result, ResultData, ResultPart, ValueType, Values, each_type};

/// The keys of the group and the key that varies, as text; `None` where a cell has no key.
fn keys(case: &Case, item: u32, place: &[usize], at: usize) -> Vec<Option<String>> {
    let spec = &case.spec;
    let text = |values: &ArrayRef, at: u32| {
        let text = cast(values, &DataType::Utf8).unwrap();
        (at != KeyLayout::MISSING).then(|| text.as_string::<i32>().value(at as usize).to_string())
    };
    let of_group = spec.group_keys.iter().map(|(_, values)| text(values, spec.group_of_item[item as usize]));
    let varying = spec.keys.iter().map(|(_, key)| match key {
        KeyLayout::Cell { dimension } => Some(place[*dimension].to_string()),
        KeyLayout::Axis { dimension, group, values } => text(values, group[place[*dimension]]),
        KeyLayout::Raster(labels) => {
            let [row, column] = place[place.len() - 2..] else { unreachable!() };
            let (_, _, group) = labels.runs(row, column..column + 1).next().unwrap();
            text(&labels.values, group)
        }
        KeyLayout::Range { column, .. } | KeyLayout::Hashed { column, .. } => {
            let column = &case.columns[*column];
            let valid = column.valid.as_ref().is_none_or(|valid| valid[at] != 0);
            valid.then(|| each_type!(&column.values, values => values[at].to_string()))
        }
    });
    of_group.chain(varying).collect()
}

/// JSON as Python reads it, with NaN.
fn list(values: &Values<'_>, valid: Option<&[u8]>) -> String {
    let values = each_type!(values, values => format!("{:?}", &values[..])).replace("inf", "Infinity");
    format!(r#"{{"values": {values}, "valid": {}}}"#, valid.map_or("null".into(), |valid| format!("{valid:?}")))
}

fn texts(keys: &[Vec<Option<String>>]) -> String {
    let text = |key: &Option<String>| key.as_ref().map_or("null".to_string(), |key| format!("{key:?}"));
    let row = |row: &Vec<Option<String>>| format!("[{}]", row.iter().map(text).collect::<Vec<_>>().join(","));
    format!("[{}]", keys.iter().map(row).collect::<Vec<_>>().join(","))
}

fn from_arrow(column: &ArrayRef) -> (Values<'static>, Vec<u8>) {
    let mut values = Values::zeros(ValueType::from_arrow(column.data_type()).unwrap(), column.len());
    if let Values::Bool(values) = &mut values {
        let column = column.as_boolean();
        values.to_mut().iter_mut().enumerate().for_each(|(at, v)| *v = column.value(at) as u8);
    } else {
        let (data, bytes) = (column.to_data(), values.as_bytes_mut());
        assert_eq!(data.offset(), 0);
        bytes.copy_from_slice(&data.buffers()[0][..bytes.len()]);
    }
    (values, (0..column.len()).map(|at| column.is_valid(at) as u8).collect())
}

/// One line per part: its keys and its columns.
fn result(case: &Case, parts: &[ResultPart]) -> String {
    let spec = &case.spec;
    let part = |part: &ResultPart| {
        let (keys, columns) = match &part.data {
            ResultData::Table(table) => {
                assert_eq!(Some(table.schema()), spec.table_schema());
                let first = spec.group_keys.len() + spec.keys.len();
                let text = |at| cast(table.column(at), &DataType::Utf8).unwrap();
                let texts: Vec<_> = (0..first).map(text).collect();
                let row = |row| texts.iter().map(|key| Some(key.as_string::<i32>().value(row).into())).collect();
                let columns = table.columns()[first..].iter().map(from_arrow);
                let columns = columns.zip(&spec.aggregates).map(|((values, valid), aggregate)| {
                    assert!(aggregate.function != Function::Count || !valid.contains(&0), "a count is never missing");
                    list(&values, Some(&valid))
                });
                ((0..table.num_rows()).map(row).collect::<Vec<_>>(), columns.collect::<Vec<_>>())
            }
            ResultData::Tables(_) => panic!("a case gives tables that are made"),
            ResultData::Block { group, block, shape, columns } => {
                assert!(spec.grid.item_axis.is_none_or(|axis| shape[axis] == 1));
                let item = spec.group_of_item.iter().position(|of| of == group).unwrap() as u32;
                let row = |at| keys(case, item, &case.place(item, *block, &shape.place(at)).0, 0);
                for (column, aggregate) in columns.iter().zip(&spec.aggregates) {
                    assert_eq!((column.values.value_type(), column.values.len()), (aggregate.result, shape.cells()));
                }
                let columns = columns.iter().map(|column| list(&column.values, column.valid.as_deref()));
                ((0..shape.cells()).map(row).collect(), columns.collect())
            }
        };
        format!(r#"{{"keys": {}, "columns": [{}]}}"#, texts(&keys), columns.join(","))
    };
    format!("[{}]", parts.iter().map(part).collect::<Vec<_>>().join(","))
}

fn write(case: &Case, found: &Result<Vec<ResultPart>>, out: &mut String) {
    let spec = &case.spec;
    let mut of_cell = vec![vec![]; case.columns[0].values.len()];
    for (item, block) in case.blocks() {
        let shape = spec.grid.shape(item, block);
        for cell in 0..shape.cells() {
            let (place, at) = case.place(item, block, &shape.place(cell));
            of_cell[at] = keys(case, item, &place, at);
        }
    }
    let columns = case.columns.iter().map(|column| {
        let values = list(&column.values, column.valid.as_deref());
        format!(r#"["{}", {values}]"#, column.values.value_type().name())
    });
    let aggregates = spec.aggregates.iter().map(|aggregate| {
        let column = aggregate.column.map_or("null".into(), |column| column.to_string());
        let function = format!("{:?}", aggregate.function).to_lowercase();
        format!(r#"["{function}", {column}, "{}"]"#, aggregate.result.name())
    });
    let (parts, error) = match found {
        Ok(parts) => (result(case, parts), "null".to_string()),
        Err(error) => ("[]".to_string(), format!("{:?}", error.message)),
    };
    let selected = case.selected.as_ref().map_or("null".into(), |kept| format!("{kept:?}"));
    let layout = format!("{:?} by {:?}", spec.grid, spec.keys.iter().map(|(name, _)| name).collect::<Vec<_>>());
    writeln!(
        out,
        r#"{{"layout": {layout:?}, "by_cell": {}, "keys": {}, "selected": {selected}, "columns": [{}], "aggregates": [{}], "error": {error}, "parts": {parts}}}"#,
        case.by_cell(),
        texts(&of_cell),
        columns.collect::<Vec<_>>().join(","),
        aggregates.collect::<Vec<_>>().join(","),
    )
    .unwrap();
}

/// `NAUTILUS_CASES` sets the number of cases and `NAUTILUS_SEED` the first seed.
#[test]
fn random_reductions_equal_numpy_and_pyarrow() {
    let number = |name: &str, default: u64| std::env::var(name).map_or(default, |text| text.parse().unwrap());
    let (cases, first) = (number("NAUTILUS_CASES", 400), number("NAUTILUS_SEED", 1));
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    let python = std::env::var("PYO3_PYTHON").unwrap_or(format!("{root}/.venv/bin/python"));
    let file = format!("{}/reductions-{}.jsonl", env!("CARGO_TARGET_TMPDIR"), std::process::id());
    let recorder = Arc::new(StoreRecorder::new(Arc::new(EventLog::new(Tier::Off, 0))));
    let spill = nautilus_store::spill(None, Some(recorder.clone())).unwrap();
    let mut out = String::new();
    for seed in first..first + cases {
        let mut random = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let case = Case::random(&mut random);
        write(&case, &case.run(&mut random, &spill), &mut out);
    }
    assert!(recorder.spill_bytes_written.value() > 0, "no bucket was written out");
    std::fs::write(&file, out).unwrap();
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/against_numpy.py");
    let status = Command::new(&python).args(["-P", script, &file, &first.to_string()]).status();
    std::fs::remove_file(&file).unwrap();
    assert!(status.unwrap_or_else(|e| panic!("{python}: {e}")).success());
}
