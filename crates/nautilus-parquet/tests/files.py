"""Parquet files for the tests of nautilus-parquet, written and read by pyarrow.

`files.py write FOLDER` writes datasets and the expected cells beside them; `files.py check FILE` reads a file that the
engine wrote.
"""

import json
import pathlib
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

TYPES = [
    "bool",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float32",
    "float64",
]
HIGH = {"uint32": 3_000_000_000, "uint64": 5_000_000_000, "int64": -5_000_000_000}


def column(rng: np.random.Generator, of: str, rows: int, nulls: float) -> pa.Array:
    if of.startswith("float"):
        cells = rng.normal(0, 100, rows).astype(of)
        # NaN is a value and no null.
        cells[rng.random(rows) < 0.1] = np.nan
    elif of == "bool":
        cells = rng.integers(0, 2, rows).astype(bool)
    else:
        cells = (rng.integers(0, 100, rows) + HIGH.get(of, 0)).astype(of)
    return pa.array(cells, mask=rng.random(rows) < nulls, from_pandas=False)


def expect(folder: pathlib.Path, name: str) -> dict:
    """The cells as pyarrow reads them, and the range that a footer has to give for the integers."""
    table = pq.read_table(folder / name)
    ranges, counts = {}, {}
    for field, values in zip(table.schema, table.columns, strict=True):
        if str(field.type) not in ("bool", "halffloat") and not pa.types.is_primitive(field.type):
            continue
        whole = values.combine_chunks()
        valid = np.asarray(whole.is_valid())
        cells = whole.fill_null(False if pa.types.is_boolean(field.type) else 0).to_numpy(
            zero_copy_only=False
        )
        cells.tofile(folder / f"{name}-{field.name}.values")
        valid.astype("u1").tofile(folder / f"{name}-{field.name}.valid")
        counts[field.name] = int((~valid).sum())
        if pa.types.is_integer(field.type) and valid.any():
            ranges[field.name] = [int(cells[valid].min()), int(cells[valid].max())]
    return {
        "name": name,
        "columns": list(counts),
        "nulls": counts,
        "ranges": ranges,
        "rows": len(table),
    }


def write(folder: pathlib.Path) -> None:
    rng, cases = np.random.default_rng(4), []
    ways = [
        {"compression": "snappy"},
        {"compression": "zstd", "use_dictionary": False, "data_page_version": "2.0"},
        {"compression": "none", "use_dictionary": ["int16", "float64"]},
        {
            "compression": "snappy",
            "use_dictionary": False,
            "column_encoding": {"int64": "DELTA_BINARY_PACKED"},
        },
    ]
    for number, how in enumerate(ways):
        for nulls in (0.0, 0.2):
            name = f"types{number}{'-nulls' if nulls else ''}"
            (folder / name).mkdir()
            for part in range(2):
                rows = int(rng.integers(100_000, 150_000)) if part else 1000
                table = pa.table({of: column(rng, of, rows, nulls) for of in TYPES})
                pq.write_table(
                    table, folder / name / f"{part}.parquet", row_group_size=70_001, **how
                )
            cases.append(expect(folder, name))

    # A row group of nulls only states no range, and needs none. A nested column lies before the flat ones, and one file
    # says that its column cannot have nulls.
    (folder / "odd").mkdir()
    lists = pa.array([[1, 2], [3]] * 5)
    keys = pa.array([None] * 5 + [7, 9, None, 8, 7], pa.int32())
    pq.write_table(
        pa.table({"list": lists, "key": keys}), folder / "odd/a.parquet", row_group_size=5
    )
    schema = pa.schema([pa.field("list", lists.type), pa.field("key", pa.int32(), nullable=False)])
    table = pa.table({"list": lists, "key": pa.array(range(5, 15), pa.int32())}, schema=schema)
    pq.write_table(table, folder / "odd/b.parquet")
    cases.append(expect(folder, "odd"))
    (folder / "odd/note.txt").write_text("no Parquet file")

    table = pa.table({"key": pa.array([1, 2, 3]), "text": pa.array(["a", "b", "c"])})
    pq.write_table(table, folder / "silent.parquet", write_statistics=False)
    pq.write_table(table, folder / "gzip.parquet", compression={"key": "gzip", "text": "snappy"})
    pq.write_table(table.slice(0, 0), folder / "empty.parquet")
    (folder / "differ").mkdir()
    pq.write_table(table, folder / "differ/a.parquet")
    pq.write_table(table.rename_columns(["key", "other"]), folder / "differ/b.parquet")
    (folder / "conflict").mkdir()
    pq.write_table(
        pa.table({"key": pa.array([1, 2, 3], pa.int64())}), folder / "conflict/a.parquet"
    )
    pq.write_table(
        pa.table({"key": pa.array(["1", "2", "3"], pa.string())}), folder / "conflict/b.parquet"
    )
    (folder / "none").mkdir()
    (folder / "cases.json").write_text(json.dumps(cases))


def check(file: pathlib.Path) -> None:
    """The table that `written.rs` makes."""
    expected = json.loads(file.with_suffix(".json").read_text())
    table = pq.read_table(file)
    assert {f.name: str(f.type) for f in table.schema} == expected["types"], table.schema
    assert table.to_pydict() == expected["columns"]


if __name__ == "__main__":
    {"write": write, "check": check}[sys.argv[1]](pathlib.Path(sys.argv[2]))
