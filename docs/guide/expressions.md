# Transformations & expressions

A `Dataset` is immutable and lazy. Transformation methods append steps to the query plan without opening files or
allocating data buffers.

## Row and column operations

| Method | Description |
|---|---|
| `.filter(condition)` | Keep rows where boolean `condition` evaluates to `True` (`False` and `null` are dropped). |
| `.select(*names, **columns)` | Keep listed columns and/or compute new columns via `name=expr` (or `name=nt.raster(...)`). |
| `.with_columns(**columns)` | Add or replace one or more columns via `name=expr` (or `name=nt.raster(...)`), keeping all others. |
| `.with_column(name, value)` | Single-column shorthand for `.with_columns(...)`. |
| `.drop(*names)` | Drop the listed columns and keep all others. |
| `.rename({old: new})` | Rename columns while keeping all others. |

```python
import nautilus as nt
from nautilus import col

warm = (
    nt.read_parquet("readings.parquet")
    .rename({"station": "site"})
    .with_columns(temp_f=col("temperature") * 1.8 + 32)
    .drop("temperature")
    .filter(col("temp_f") > 55.0)
)
warm.collect()
# [{'site': 1, 'temp_f': 68.0}, {'site': 2, 'temp_f': 86.0},
#  {'site': 3, 'temp_f': 57.2}, {'site': 3, 'temp_f': 75.2}]
```

Ungrouped pipelines (`filter`, `select`, `with_column`, `drop`, `rename`) stream straight through `scan → encode` with
zero aggregation state and can be written to Parquet/Zarr/GeoTIFF or collected directly to PyArrow.

## Expression reference

Build expressions from `col("name")` and `nt.lit(value)` (Python ints, floats, and bools are promoted automatically when
combined with an `Expr`).

| Category | Expressions | Notes |
|---|---|---|
| Arithmetic | `a + b`, `a - b`, `a * b`, `a % b` | Promoted numeric type; integer overflow wraps |
| Division & power | `a / b`, `a ** b` | `float32` if both inputs are `float32`, otherwise `float64` |
| Unary & math | `-a`, `a.abs()`, `a.sqrt()`, `a.log()` | `log()` is natural logarithm ($\ln$) |
| Comparisons | `==`, `!=`, `<`, `<=`, `>`, `>=`, `a.between(lo, hi)` | `between` is inclusive on both ends; integers compare against float literals |
| Boolean logic | `a & b`, `a \| b`, `~a` | Three-valued (Kleene) logic; parenthesize comparisons (`(a > 0) & (b < 10)`) |
| Null handling | `a.is_null()`, `a.is_not_null()`, `a.fill_null(val)` | Replace or test missing values |
| Conditional | `nt.when(cond).then(a).otherwise(b)` | `null` condition takes the `otherwise` branch |
| Set membership | `a.is_in([...])` | Match against a literal list of ints, floats, bools, or strings |
| Type casting | `a.cast("float32")` | Accepts NumPy dtype names (`int8`–`int64`, `uint8`–`uint64`, `float32`, `float64`, `bool`) |

```python
temp = col("temperature")
tagged = (
    nt.read_parquet("readings.parquet")
    .select(
        "station",
        filled=temp.fill_null(0.0),
        bucket=nt.when(temp >= 20.0).then(nt.lit(1)).otherwise(nt.lit(0)),
    )
    .filter(col("station").is_in([1, 2]))
)
tagged.collect()
# [{'station': 1, 'filled': 10.0, 'bucket': 0},
#  {'station': 1, 'filled': 20.0, 'bucket': 1},
#  {'station': 2, 'filled': 0.0, 'bucket': 0},
#  {'station': 2, 'filled': 30.0, 'bucket': 1}]
```

## Type promotion and null semantics

- **Automatic numeric promotion:** Compatible numeric types promote losslessly (e.g. `int16 + int32 → int32`,
  `int32 + float64 → float64`). Mixing `uint64` with signed integers (`int8`–`int64`) requires an explicit `.cast(...)`
  because no single native type holds both ranges losslessly.
- **Missing vs `NaN`:** Missing values (Parquet nulls, Zarr `_FillValue`/`missing_value`, GeoTIFF nodata) propagate
  through arithmetic and comparisons, except Kleene boolean logic (`False & null` is `False`; `True | null` is `True`).
  IEEE `NaN` is treated as a float value, not a missing value.
- **Strings, dates, and timestamps:** Supported for pass-through projections, `is_in([...])` (strings), null checks, and
  `group_by` keys. String manipulation functions and date arithmetic are out of scope — collect compact outputs and
  transform them in PyArrow.
