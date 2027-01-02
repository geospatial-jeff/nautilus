//! The plan as Python writes it: one JSON document and a list of constants.
//!
//! The document says what is to be computed, in the verbs that the user wrote, and nothing about how. It holds no
//! data: tables and rasters are [`Constant`]s, which the document names by their place in the list. Both sides check
//! it: Python that a name or a type is right, while the user's line is at hand, and the planner once more, because a
//! document can also come from a file.
//!
//! `tests/plans/` has the documents of the three target jobs. They are the reference for both sides of the binding.
//!
//! ```json
//! {
//!   "version": 2,
//!   "nodes": [
//!     {"read_parquet": {"path": "/data/input"}},
//!     {"group_by": {"input": 0, "keys": ["key"], "aggregates": [
//!       {"name": "total", "function": "sum", "value": {"column": "value"}},
//!       {"name": "n", "function": "count", "value": {"column": "value"}}]}}
//!   ],
//!   "outputs": [{"input": 1, "sink": "collect"}]
//! }
//! ```

use std::sync::Arc;

use arrow::array::RecordBatch;
use serde::{Deserialize, Serialize};

use crate::physical::{Function, Labels};
use crate::{Error, Result, Scalar, ValueType};

/// The version that this engine reads. It rises with every change that an older reader would misunderstand.
pub const VERSION: u32 = 2;

/// A whole computation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    /// Must be [`VERSION`].
    pub version: u32,
    /// Each node's inputs come before it. Two nodes with the same input share it, which is how two outputs share a
    /// scan.
    pub nodes: Vec<Node>,
    /// What the run produces.
    pub outputs: Vec<Output>,
}

/// One verb. `input` is the place of a node in [`Plan::nodes`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Node {
    /// One or more Parquet files, directories (including nested Hive partitions), or glob patterns.
    ReadParquet {
        /// A path, directory, or glob pattern (or the first path when `paths` is set).
        path: String,
        /// Explicit list of paths/globs when reading multiple Parquet inputs together.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        paths: Vec<String>,
    },
    /// The arrays of a Zarr group (or Kerchunk Parquet reference directory) that have the dimensions of its largest
    /// one, and their coordinate arrays.
    ReadZarr {
        /// A path or an address.
        path: String,
        /// A stored value that means missing, beside what the attributes declare.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        missing: Option<Literal>,
        /// Explicit per-bucket S3 storage settings (region, anonymous, endpoint) for data or virtual chunk buckets.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        storage: Vec<StorageBucketConfig>,
    },
    /// An in-memory VirtualiZarr `ManifestStore` (Zarr v3 metadata JSON + Arrow chunk manifest table).
    ReadVirtualZarr {
        /// Human-readable label used in error messages (e.g. `"virtualizarr"`).
        label: String,
        /// JSON document with `arrays` (map of array name -> Zarr v3 metadata) and optional `attributes`.
        metadata: String,
        /// The [`Constant::Table`] with columns `array`, `chunk_index`, `path`, `offset`, `length` (and optional `inline`).
        manifest: usize,
        /// A stored value that means missing, beside what the attributes declare.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        missing: Option<Literal>,
        /// Explicit per-bucket S3 storage settings for virtual chunk target buckets.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        storage: Vec<StorageBucketConfig>,
    },
    /// An Icechunk repository (Spec V1 or V2) with native, inline, and authorized virtual chunks.
    ReadIcechunk {
        /// Repository root path or URI (`s3://...`, `https://...`, or local path).
        path: String,
        /// Group path inside the repository (defaults to `"/"`).
        #[serde(default = "default_group_path", skip_serializing_if = "is_root_group")]
        group: String,
        /// Optional branch name to open (defaults to `"main"` if neither `tag` nor `snapshot` is set).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        branch: Option<String>,
        /// Optional immutable tag name to open.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tag: Option<String>,
        /// Optional explicit snapshot ID to open.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        snapshot: Option<String>,
        /// Authorized virtual chunk containers (required when reading arrays with virtual chunks).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        virtual_containers: Vec<VirtualContainerSpec>,
        /// A stored value that means missing, beside what the attributes declare.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        missing: Option<Literal>,
        /// Explicit per-bucket S3 storage settings for the repository or virtual chunk containers.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        storage: Vec<StorageBucketConfig>,
    },
    /// GeoTIFFs that show the same ground, one or more per row of a table. The columns of the table that hold no
    /// addresses are constant within an item.
    ReadGeotiff {
        /// The [`Constant::Table`] with a row per item.
        items: usize,
        /// The columns of pixels.
        bands: Vec<ImageBand>,
        /// The part of the ground to read, in pixels of the finest band. `None` reads the full image extent.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        window: Option<Window>,
    },
    /// Keeps the rows for which `condition` is true.
    Filter {
        #[allow(missing_docs)]
        input: usize,
        #[allow(missing_docs)]
        condition: Expr,
    },
    /// Replaces (or updates, when `keep_existing` is true) the columns.
    Select {
        #[allow(missing_docs)]
        input: usize,
        /// The new columns, each computed from the old ones.
        columns: Vec<Named>,
        /// Columns whose values are labels of a raster. They can only be keys.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        rasters: Vec<NamedRaster>,
        /// When true, retain all columns from `input` not listed in `drop` or replaced by `columns`/`rasters`.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        keep_existing: bool,
        /// Column names removed when `keep_existing` is true.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        drop: Vec<String>,
    },
    /// One row per distinct value of the keys. Rows with a missing key are skipped unless `drop_nulls` is false.
    GroupBy {
        #[allow(missing_docs)]
        input: usize,
        /// Names of columns or dimensions.
        keys: Vec<String>,
        #[allow(missing_docs)]
        aggregates: Vec<AggregateCall>,
        /// Whether rows with any missing grouping key are skipped (default `true`).
        #[serde(default = "default_true", skip_serializing_if = "is_true")]
        drop_nulls: bool,
    },
}

fn default_true() -> bool {
    true
}

fn is_true(v: &bool) -> bool {
    *v
}

fn default_group_path() -> String {
    "/".to_string()
}

fn is_root_group(v: &str) -> bool {
    v == "/"
}

/// Explicit per-bucket S3 storage settings carried in the plan so every worker uses identical credentials/region.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StorageBucketConfig {
    /// S3 bucket name (e.g. `"noaa-goes16"`).
    pub bucket: String,
    /// Explicit AWS region (e.g. `"us-east-1"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    /// Whether to send unsigned (anonymous) requests to this bucket.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub anonymous: bool,
    /// Optional custom S3-compatible endpoint URL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
}

/// An authorized virtual chunk container for [`Node::ReadIcechunk`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VirtualContainerSpec {
    /// Authorized URL prefix (e.g. `"s3://noaa-goes16/"`, `"file:///data/"`).
    pub url_prefix: String,
    /// Optional Icechunk V2 named container key for `vcc://<name>/<rel>` URLs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// A column of a [`Node::Select`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(missing_docs)]
pub struct Named {
    pub name: String,
    pub value: Expr,
}

/// A raster as a column.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedRaster {
    #[allow(missing_docs)]
    pub name: String,
    /// The [`Constant::Raster`].
    pub constant: usize,
}

/// An aggregate as the user wrote it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AggregateCall {
    /// The column of the result.
    pub name: String,
    #[allow(missing_docs)]
    pub function: Function,
    /// What is aggregated. Absent only for a count of rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Expr>,
    /// The type of the result, if the user set it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cast: Option<ValueType>,
}

/// A band of a [`Node::ReadGeotiff`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageBand {
    /// The column that it becomes.
    pub name: String,
    /// The column of the items with the addresses of its images. Several bands may name the same one.
    pub image: String,
    /// Which sample of a pixel it is, counted from 1.
    pub sample: u16,
    /// A stored value that means missing, beside the nodata value of the file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<Literal>,
}

/// A rectangle of an image in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(missing_docs)]
pub struct Window {
    pub row: u64,
    pub column: u64,
    pub height: u64,
    pub width: u64,
}

/// One result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Output {
    /// The node whose rows are written.
    pub input: usize,
    /// Where they go.
    pub sink: SinkCall,
}

/// Where a result goes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum SinkCall {
    /// Back to Python as an Arrow table.
    Collect,
    /// One Parquet file.
    WriteParquet {
        #[allow(missing_docs)]
        path: String,
    },
    /// A Zarr v3 group with one array per output column (and optional Zarr v3 `sharding_indexed` shards).
    WriteZarr {
        #[allow(missing_docs)]
        path: String,
        /// Optional Zarr v3 shard shape (each entry must be a positive multiple of the output chunk size).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        shard_shape: Option<Vec<u64>>,
    },
    /// A single tiled Cloud-Optimized GeoTIFF (one band per output column).
    WriteGeotiff {
        #[allow(missing_docs)]
        path: String,
    },
}

/// A value per cell, computed from the columns of the same cell.
///
/// An operation with a missing operand gives a missing cell, except that `and` and `or` follow Arrow's three-valued
/// logic. NaN is a value.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Expr {
    /// A column of the input, by name.
    Column(String),
    /// The same value for all cells. It takes the type of the other operand, as a Python number does in numpy.
    Literal(Literal),
    /// The value in another type.
    Cast {
        #[allow(missing_docs)]
        value: Box<Expr>,
        #[allow(missing_docs)]
        to: ValueType,
    },
    /// Two operands (numeric operands safely promote to a common type).
    Binary {
        #[allow(missing_docs)]
        op: BinaryOp,
        #[allow(missing_docs)]
        left: Box<Expr>,
        #[allow(missing_docs)]
        right: Box<Expr>,
    },
    /// A unary operation on one operand.
    Unary {
        #[allow(missing_docs)]
        op: UnaryOp,
        #[allow(missing_docs)]
        value: Box<Expr>,
    },
    /// Conditional expression: `then` where `condition` is true (and not missing), else `otherwise`.
    When {
        #[allow(missing_docs)]
        condition: Box<Expr>,
        #[allow(missing_docs)]
        then: Box<Expr>,
        #[allow(missing_docs)]
        otherwise: Box<Expr>,
    },
    /// The negation of a bool.
    Not(Box<Expr>),
    /// Whether the value is one of a list.
    IsIn {
        #[allow(missing_docs)]
        value: Box<Expr>,
        #[allow(missing_docs)]
        values: Vec<Literal>,
    },
}

/// What [`Expr::Unary`] computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[allow(missing_docs)]
pub enum UnaryOp {
    Neg,
    Abs,
    Sqrt,
    Ln,
    IsNull,
    IsNotNull,
}

/// What [`Expr::Binary`] computes. Comparisons give a bool; `and` and `or` take bools.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[allow(missing_docs)]
pub enum BinaryOp {
    Add,
    Subtract,
    Multiply,
    /// Of integers in float64, as `/` in Python.
    Divide,
    /// Remainder (`%`). Division by zero produces 0 for integers and NaN for floats.
    Remainder,
    /// Power (`**`), evaluated in floating point.
    Power,
    Equal,
    NotEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    And,
    Or,
}

/// A number or a bool written into the plan. JSON has no NaN and no infinity, so these are the texts `"NaN"`,
/// `"Infinity"` and `"-Infinity"`. A whole number that does not fit into 64 bits with a sign is refused.
///
/// Two literals are equal if a plan writes them the same way, so NaN is equal to itself, and 0.0 not to -0.0.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(untagged)]
#[allow(missing_docs)]
pub enum Literal {
    Bool(bool),
    Int(i64),
    Float(#[serde(with = "float")] f64),
}

impl PartialEq for Literal {
    fn eq(&self, other: &Literal) -> bool {
        match (self, other) {
            (Literal::Bool(a), Literal::Bool(b)) => a == b,
            (Literal::Int(a), Literal::Int(b)) => a == b,
            (Literal::Float(a), Literal::Float(b)) => a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
            _ => false,
        }
    }
}

impl From<Literal> for Scalar {
    fn from(literal: Literal) -> Scalar {
        match literal {
            Literal::Bool(value) => Scalar::Bool(value),
            Literal::Int(value) => Scalar::Int(value.into()),
            Literal::Float(value) => Scalar::Float(value),
        }
    }
}

mod float {
    use std::fmt;

    use serde::de::{Error, Visitor};
    use serde::{Deserializer, Serializer};

    const NAMES: [(&str, f64); 3] = [("NaN", f64::NAN), ("Infinity", f64::INFINITY), ("-Infinity", f64::NEG_INFINITY)];

    pub fn serialize<S: Serializer>(number: &f64, to: S) -> Result<S::Ok, S::Error> {
        match NAMES.iter().find(|(_, special)| number.total_cmp(special).is_eq() || number.is_nan()) {
            Some((name, _)) => to.serialize_str(name),
            None => to.serialize_f64(*number),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(from: D) -> Result<f64, D::Error> {
        from.deserialize_any(Float)
    }

    /// Takes no whole numbers: one that `Literal::Int` could not take would be rounded here without an error.
    struct Float;

    impl Visitor<'_> for Float {
        type Value = f64;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a number with a fraction, NaN, Infinity or -Infinity")
        }
        fn visit_f64<E: Error>(self, number: f64) -> Result<f64, E> {
            Ok(number)
        }
        fn visit_str<E: Error>(self, text: &str) -> Result<f64, E> {
            let known = NAMES.iter().find(|(name, _)| *name == text);
            known.map(|(_, number)| *number).ok_or_else(|| E::custom(format!("{text} is no number")))
        }
    }
}

/// Data that a plan refers to by its place in the list. It is handed over by pointer, so it is not copied and does not
/// count twice.
#[derive(Clone, Debug)]
pub enum Constant {
    /// For [`Node::ReadGeotiff`].
    Table(RecordBatch),
    /// For [`NamedRaster`].
    Raster(Arc<Labels>),
}

impl Plan {
    /// Reads a document and checks its form: the version, and that every node comes after its input.
    pub fn from_json(document: &str) -> Result<Plan> {
        let plan: Plan = serde_json::from_str(document).map_err(|e| Error::invalid(format!("plan: {e}")))?;
        if plan.version != VERSION {
            return Err(Error::invalid(format!("the plan has version {}, this engine reads {VERSION}", plan.version)));
        }
        for (at, node) in plan.nodes.iter().enumerate() {
            if node.input().is_some_and(|input| input >= at) {
                return Err(Error::invalid(format!("node {at} of the plan comes before its input")));
            }
        }
        if let Some(output) = plan.outputs.iter().find(|o| o.input >= plan.nodes.len()) {
            return Err(Error::invalid(format!("the plan has no node {}", output.input)));
        }
        Ok(plan)
    }

    /// Collects all explicit per-bucket S3 storage configurations declared by source nodes in this plan.
    pub fn storage_configs(&self) -> Vec<&StorageBucketConfig> {
        let mut configs = vec![];
        for node in &self.nodes {
            match node {
                Node::ReadZarr { storage, .. }
                | Node::ReadVirtualZarr { storage, .. }
                | Node::ReadIcechunk { storage, .. } => configs.extend(storage.iter()),
                Node::ReadParquet { .. }
                | Node::ReadGeotiff { .. }
                | Node::Filter { .. }
                | Node::Select { .. }
                | Node::GroupBy { .. } => {}
            }
        }
        configs
    }
}

impl Node {
    /// The node that this one works on; `None` for a source.
    pub fn input(&self) -> Option<usize> {
        match self {
            Node::ReadParquet { .. }
            | Node::ReadZarr { .. }
            | Node::ReadVirtualZarr { .. }
            | Node::ReadIcechunk { .. }
            | Node::ReadGeotiff { .. } => None,
            Node::Filter { input, .. } | Node::Select { input, .. } | Node::GroupBy { input, .. } => Some(*input),
        }
    }
}

impl Expr {
    /// The column of this name.
    pub fn column(name: &str) -> Expr {
        Expr::Column(name.to_string())
    }
    /// `left op right`.
    pub fn binary(op: BinaryOp, left: Expr, right: Expr) -> Expr {
        Expr::Binary { op, left: Box::new(left), right: Box::new(right) }
    }
    /// The value in another type.
    pub fn cast(self, to: ValueType) -> Expr {
        Expr::Cast { value: Box::new(self), to }
    }
}
