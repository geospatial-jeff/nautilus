//! Traces every name of a plan back to its source.
//!
//! `filter`, `select` and `group_by` each see the names that the verb before them leaves. The stages know only the
//! columns of the source, so each expression is rewritten in terms of those, and what is wrong with a name is found
//! out here, where the verb that used it is known. Every message begins with that verb, as the user wrote it.

use std::collections::HashSet;
use std::sync::Arc;

use arrow::array::ArrayRef;
use arrow::datatypes::DataType;
use nautilus_core::physical::{Labels, OutputColumns};
use nautilus_core::plan::{
    AggregateCall, BinaryOp, Constant, Expr, ImageBand, Literal, Node, Plan, VirtualContainerSpec, Window,
};
use nautilus_core::{Error, Result, SchemaColumn, Source, ValueType, Varies};
use nautilus_expr::ResultColumn;

/// A source node extracted from a [`Plan`], guaranteed to be one of the read verbs.
#[derive(Clone, Debug, PartialEq)]
pub enum SourceNode<'a> {
    Parquet {
        path: &'a str,
        paths: &'a [String],
    },
    Zarr {
        path: &'a str,
        missing: Option<Literal>,
    },
    VirtualZarr {
        label: &'a str,
        metadata: &'a str,
        manifest: usize,
        missing: Option<Literal>,
    },
    Icechunk {
        path: &'a str,
        group: &'a str,
        branch: Option<&'a str>,
        tag: Option<&'a str>,
        snapshot: Option<&'a str>,
        virtual_containers: &'a [VirtualContainerSpec],
        missing: Option<Literal>,
    },
    Geotiff {
        items: usize,
        bands: &'a [ImageBand],
        window: Option<Window>,
    },
}

/// What a name stands for.
#[derive(Clone, Debug)]
pub enum Meaning {
    /// A value per cell, computed from the source's columns.
    Cells(Expr),
    /// Non-numeric Arrow column per cell (`Utf8`, `LargeUtf8`, `Date32`, `Date64`, `Timestamp`).
    Extra { name: String, data_type: DataType },
    /// One value per item, constant within a split.
    Item(ArrayRef),
    /// One value per place along a dimension.
    Axis { dimension: usize, values: ArrayRef },
    /// The place along a dimension for which the source has no column.
    Dimension(usize),
    /// The labels of a raster constant.
    Raster(Arc<Labels>),
}

/// Whether a non-numeric Arrow column type is supported as a hash key and ungrouped pass-through column.
pub fn is_supported_extra(dt: &DataType) -> bool {
    matches!(dt, DataType::Date32 | DataType::Date64 | DataType::Timestamp(_, _) | DataType::Utf8 | DataType::LargeUtf8)
}

/// The names that a verb leaves, and which rows.
struct Scope {
    names: Vec<(String, Meaning)>,
    /// Bare dimension names added by `of_source` (e.g. Parquet's `"row"`), omitted from ungrouped outputs unless
    /// explicitly selected.
    implicit_dims: HashSet<String>,
    /// Other names that the user could have written here. No verb uses them, so the source was opened without them.
    unused: Vec<String>,
    filter: Option<Expr>,
}

/// A `group_by` in terms of the source.
pub struct Grouping<'a> {
    pub filter: Option<Expr>,
    pub keys: Vec<(&'a str, Meaning)>,
    /// Each with the value that it aggregates.
    pub aggregates: Vec<(&'a AggregateCall, Option<Expr>)>,
    /// Whether rows with any missing key are dropped.
    pub drop_nulls: bool,
}

/// Either a grouped output (with optional post-aggregation `filter`/`select` nodes) or an ungrouped output.
pub enum OutputSpec<'a> {
    Grouped { grouping: Grouping<'a>, trailing: Vec<&'a Node> },
    Ungrouped { filter: Option<Expr>, columns: Vec<(String, Meaning)> },
}

/// The source node that a node's rows come from.
pub fn source_of(plan: &Plan, mut at: usize) -> SourceNode<'_> {
    loop {
        match &plan.nodes[at] {
            Node::ReadParquet { path, paths } => return SourceNode::Parquet { path, paths },
            Node::ReadZarr { path, missing, .. } => return SourceNode::Zarr { path, missing: *missing },
            Node::ReadVirtualZarr { label, metadata, manifest, missing, .. } => {
                return SourceNode::VirtualZarr { label, metadata, manifest: *manifest, missing: *missing };
            }
            Node::ReadIcechunk { path, group, branch, tag, snapshot, virtual_containers, missing, .. } => {
                return SourceNode::Icechunk {
                    path,
                    group,
                    branch: branch.as_deref(),
                    tag: tag.as_deref(),
                    snapshot: snapshot.as_deref(),
                    virtual_containers,
                    missing: *missing,
                };
            }
            Node::ReadGeotiff { items, bands, window } => {
                return SourceNode::Geotiff { items: *items, bands, window: *window };
            }
            Node::Filter { input, .. } | Node::Select { input, .. } | Node::GroupBy { input, .. } => at = *input,
        }
    }
}

/// The names that a plan takes from its source, each once, plus whether any output needs all source columns
/// (an ungrouped read without an explicit column-narrowing `select`).
pub fn used(plan: &Plan) -> (Vec<String>, bool) {
    let mut found: Vec<String> = vec![];
    let mut needs_all = false;
    for output in &plan.outputs {
        let (mut at, mut names, mut all) = (Some(output.input), vec![], true);
        // From the last verb to the first. A `select` (without `keep_existing`) hides earlier names.
        while let Some(node) = at.map(|at| &plan.nodes[at]) {
            match node {
                Node::GroupBy { keys, aggregates, .. } => {
                    all = false;
                    names = keys.iter().map(String::as_str).collect();
                    aggregates.iter().filter_map(|call| call.value.as_ref()).for_each(|expr| columns(expr, &mut names));
                }
                Node::Filter { condition, .. } => columns(condition, &mut names),
                Node::Select { columns: selected, keep_existing, .. } => {
                    if !*keep_existing {
                        all = false;
                        names.clear();
                    }
                    selected.iter().for_each(|column| columns(&column.value, &mut names));
                }
                Node::ReadParquet { .. }
                | Node::ReadZarr { .. }
                | Node::ReadVirtualZarr { .. }
                | Node::ReadIcechunk { .. }
                | Node::ReadGeotiff { .. } => {}
            }
            at = node.input();
        }
        needs_all |= all;
        for name in names {
            if !found.iter().any(|known| known == name) {
                found.push(name.to_string());
            }
        }
    }
    (found, needs_all)
}

/// Adds the names of the columns that an expression reads.
pub fn columns<'a>(expr: &'a Expr, to: &mut Vec<&'a str>) {
    match expr {
        Expr::Column(name) => to.push(name),
        Expr::Literal(_) => {}
        Expr::Cast { value, .. } | Expr::Unary { value, .. } | Expr::Not(value) | Expr::IsIn { value, .. } => {
            columns(value, to)
        }
        Expr::Binary { left, right, .. } => {
            columns(left, to);
            columns(right, to);
        }
        Expr::When { condition, then, otherwise } => {
            columns(condition, to);
            columns(then, to);
            columns(otherwise, to);
        }
    }
}

/// A plan beside its source, which has been opened.
pub struct Names<'a> {
    plan: &'a Plan,
    constants: &'a [Constant],
    source: &'a dyn Source,
    /// The columns that expressions can read, and whether each can have missing cells.
    cells: Vec<(String, ValueType)>,
    missing: Vec<bool>,
    /// The names of the source that its schema leaves out.
    unused: Vec<String>,
}

impl<'a> Names<'a> {
    /// `unused` are the names that the source has and its schema leaves out.
    pub fn new(plan: &'a Plan, constants: &'a [Constant], source: &'a dyn Source, unused: Vec<String>) -> Names<'a> {
        let of_cells = source.schema().columns.iter().filter(|column| matches!(column.varies, Varies::Cells));
        let typed = of_cells.filter_map(|c| Some(((c.name.clone(), ValueType::from_arrow(&c.data_type)?), c.missing)));
        let (cells, missing) = typed.unzip();
        Names { plan, constants, source, cells, missing, unused }
    }

    /// Resolves an output node: either a `group_by` (with optional trailing `filter`/`select` transforms) or an
    /// ungrouped `filter`/`select` pipeline over the source.
    pub fn output(&self, at: usize) -> Result<OutputSpec<'a>> {
        let mut cursor = at;
        let mut trailing = vec![];
        loop {
            match &self.plan.nodes[cursor] {
                Node::GroupBy { .. } => {
                    trailing.reverse();
                    let grouping = self.grouping(cursor)?;
                    return Ok(OutputSpec::Grouped { grouping, trailing });
                }
                node @ (Node::Filter { input, .. } | Node::Select { input, .. }) => {
                    trailing.push(node);
                    cursor = *input;
                }
                Node::ReadParquet { .. }
                | Node::ReadZarr { .. }
                | Node::ReadVirtualZarr { .. }
                | Node::ReadIcechunk { .. }
                | Node::ReadGeotiff { .. } => {
                    let scope = self.scope(at)?;
                    let columns = scope
                        .names
                        .into_iter()
                        .filter(|(name, meaning)| {
                            !(matches!(meaning, Meaning::Dimension(_)) && scope.implicit_dims.contains(name))
                        })
                        .collect();
                    return Ok(OutputSpec::Ungrouped { filter: scope.filter, columns });
                }
            }
        }
    }

    /// The `group_by` at a node of the plan.
    pub fn grouping(&self, at: usize) -> Result<Grouping<'a>> {
        let Node::GroupBy { input, keys, aggregates, drop_nulls } = &self.plan.nodes[at] else {
            return Err(Error::unsupported("only the result of group_by can be written or collected yet"));
        };
        let scope = self.scope(*input)?;
        if let Some(name) = twice(keys.iter().chain(aggregates.iter().map(|call| &call.name))) {
            return Err(Error::invalid(format!("group_by: the result would have two columns {name}")));
        }
        let key = |name: &'a String| {
            let meaning = scope.find(name, "group_by")?;
            if let Meaning::Cells(_) = meaning {
                self.cells_of(name, meaning).map_err(|e| e.at("group_by"))?;
            }
            Ok((name.as_str(), meaning.clone()))
        };
        let keys = keys.iter().map(key).collect::<Result<_>>()?;
        let value = |call: &'a AggregateCall| {
            let verb = format!("group_by: {}", call.name);
            Ok((call, call.value.as_ref().map(|value| self.translate(&scope, value, "group_by", &verb)).transpose()?))
        };
        let aggregates = aggregates.iter().map(value).collect::<Result<_>>()?;
        Ok(Grouping { keys, aggregates, filter: scope.filter, drop_nulls: *drop_nulls })
    }

    /// The type of each column of an output, and whether it can have missing cells after the output's filter.
    pub fn results(&self, columns: &OutputColumns) -> Result<Vec<ResultColumn>> {
        nautilus_expr::result_columns(&self.cells, &self.missing, columns)
    }

    fn scope(&self, at: usize) -> Result<Scope> {
        match &self.plan.nodes[at] {
            Node::ReadParquet { .. }
            | Node::ReadZarr { .. }
            | Node::ReadVirtualZarr { .. }
            | Node::ReadIcechunk { .. }
            | Node::ReadGeotiff { .. } => Ok(self.of_source()),
            Node::Filter { input, condition } => {
                let mut scope = self.scope(*input)?;
                let condition = self.replace(&scope, condition, "filter")?;
                let alone = OutputColumns { filter: Some(condition.clone()), columns: vec![] };
                self.results(&alone).map_err(|e| e.at("filter"))?;
                scope.filter = Some(match scope.filter {
                    None => condition,
                    Some(before) => Expr::binary(BinaryOp::And, before, condition),
                });
                Ok(scope)
            }
            Node::Select { input, columns, rasters, keep_existing, drop } => {
                let before = self.scope(*input)?;
                let mut added = vec![];
                for column in columns {
                    let meaning = match &column.value {
                        // Only this passes on what is no value per cell.
                        Expr::Column(name) => before.find(name, "select")?.clone(),
                        value => {
                            let verb = format!("select: {}", column.name);
                            Meaning::Cells(self.translate(&before, value, "select", &verb)?)
                        }
                    };
                    added.push((column.name.clone(), meaning));
                }
                for raster in rasters {
                    let labels = self.check_raster(&raster.name, raster.constant)?;
                    added.push((raster.name.clone(), Meaning::Raster(labels)));
                }
                if let Some(name) = twice(added.iter().map(|(name, _)| name)) {
                    return Err(Error::invalid(format!("select: two columns {name}")));
                }
                if *keep_existing {
                    for name in drop {
                        before.find(name, "select")?;
                    }
                }
                let mut implicit_dims = if *keep_existing { before.implicit_dims } else { HashSet::new() };
                for (name, _) in &added {
                    implicit_dims.remove(name);
                }
                let names = if *keep_existing {
                    for name in drop {
                        implicit_dims.remove(name);
                    }
                    let mut out = Vec::with_capacity(before.names.len() + added.len());
                    for (name, meaning) in before.names {
                        if drop.contains(&name) {
                            continue;
                        }
                        if let Some(pos) = added.iter().position(|(new_name, _)| new_name == &name) {
                            out.push(added.remove(pos));
                        } else {
                            out.push((name, meaning));
                        }
                    }
                    out.extend(added);
                    out
                } else {
                    added
                };
                Ok(Scope { names, implicit_dims, unused: vec![], filter: before.filter })
            }
            Node::GroupBy { .. } => Err(Error::unsupported("a second group_by after group_by is not supported yet")),
        }
    }

    /// The source's columns, and its dimensions that have none.
    fn of_source(&self) -> Scope {
        let schema = self.source.schema();
        let meaning = |column: &SchemaColumn| match &column.varies {
            Varies::Cells => {
                if ValueType::from_arrow(&column.data_type).is_none() && is_supported_extra(&column.data_type) {
                    (
                        column.name.clone(),
                        Meaning::Extra { name: column.name.clone(), data_type: column.data_type.clone() },
                    )
                } else {
                    (column.name.clone(), Meaning::Cells(Expr::column(&column.name)))
                }
            }
            Varies::Item(values) => (column.name.clone(), Meaning::Item(values.clone())),
            Varies::Axis { dimension, values } => {
                (column.name.clone(), Meaning::Axis { dimension: *dimension, values: values.clone() })
            }
        };
        let columns = schema.columns.iter().map(meaning);
        let bare: Vec<_> =
            schema.dimensions.iter().enumerate().filter(|(_, name)| schema.column(name).is_none()).collect();
        let implicit_dims: HashSet<String> = bare.iter().map(|(_, name)| (*name).clone()).collect();
        let names = columns.chain(bare.into_iter().map(|(at, name)| (name.clone(), Meaning::Dimension(at))));
        Scope { names: names.collect(), implicit_dims, unused: self.unused.clone(), filter: None }
    }

    /// An expression over the names of `scope` as one over the source's columns, whose types fit. `verb` is what a
    /// message about a name begins with, `place` one about a type.
    fn translate(&self, scope: &Scope, expr: &Expr, verb: &str, place: &str) -> Result<Expr> {
        let translated = self.replace(scope, expr, verb)?;
        let alone = OutputColumns { filter: None, columns: vec![translated.clone()] };
        self.results(&alone).map_err(|e| e.at(place))?;
        Ok(translated)
    }

    fn replace(&self, scope: &Scope, expr: &Expr, verb: &str) -> Result<Expr> {
        let inner = |expr: &Expr| self.replace(scope, expr, verb).map(Box::new);
        Ok(match expr {
            Expr::Column(name) => return self.cells_of(name, scope.find(name, verb)?).map_err(|e| e.at(verb)),
            Expr::Literal(literal) => Expr::Literal(*literal),
            Expr::Cast { value, to } => Expr::Cast { value: inner(value)?, to: *to },
            Expr::Unary { op, value } => Expr::Unary { op: *op, value: inner(value)? },
            Expr::Binary { op, left, right } => Expr::Binary { op: *op, left: inner(left)?, right: inner(right)? },
            Expr::When { condition, then, otherwise } => {
                Expr::When { condition: inner(condition)?, then: inner(then)?, otherwise: inner(otherwise)? }
            }
            Expr::Not(value) => Expr::Not(inner(value)?),
            Expr::IsIn { value, values } => Expr::IsIn { value: inner(value)?, values: values.clone() },
        })
    }

    /// The expression that a name stands for, if it has a value per cell.
    pub fn cells_of(&self, name: &str, meaning: &Meaning) -> Result<Expr> {
        let schema = self.source.schema();
        let what = match meaning {
            Meaning::Cells(value) => {
                let mut read = vec![];
                columns(value, &mut read);
                let unreadable = read.iter().find(|name| !self.cells.iter().any(|(known, _)| known == **name));
                let Some(stored) = unreadable.and_then(|name| schema.column(name)) else { return Ok(value.clone()) };
                return Err(Error::unsupported(format!(
                    "the column {} of type {}; per cell there can only be numbers and bool",
                    stored.name, stored.data_type
                )));
            }
            Meaning::Extra { name, data_type } => {
                return Err(Error::unsupported(format!(
                    "the column {name} of type {data_type}; expressions compute with numbers and bools"
                )));
            }
            Meaning::Item(_) => "has one value per item",
            Meaning::Axis { .. } => "has one value per place along a dimension",
            Meaning::Dimension(_) => "is a dimension",
            Meaning::Raster(_) => "is a raster",
        };
        Err(Error::unsupported(format!("{name} {what}, so it can be a key of group_by and nothing else yet")))
    }

    fn check_raster(&self, name: &str, constant: usize) -> Result<Arc<Labels>> {
        let Some(Constant::Raster(labels)) = self.constants.get(constant) else {
            return Err(Error::invalid(format!("select: {name}: the constant {constant} is no raster")));
        };
        let window = self.source.grid().window();
        let Some(&[rows, columns]) = window.last_chunk::<2>() else {
            return Err(Error::invalid(format!("select: the raster {name} needs cells with two dimensions")));
        };
        let [height, width] = labels.shape;
        if [height as u64, width as u64] != [rows, columns] {
            let sizes = format!("{height} x {width} cells, the window {rows} x {columns}");
            return Err(Error::invalid(format!("select: the raster {name} has {sizes}")));
        }
        Ok(labels.clone())
    }
}

impl Scope {
    fn find(&self, name: &str, verb: &str) -> Result<&Meaning> {
        let found = self.names.iter().find(|(known, _)| known == name);
        found.map(|(_, meaning)| meaning).ok_or_else(|| {
            let names = self.names.iter().map(|(name, _)| name).chain(&self.unused);
            let names: Vec<_> = names.map(String::as_str).collect();
            Error::invalid(format!("{verb}: there is no column {name}; the columns are {}", names.join(", ")))
        })
    }
}

/// The first name that occurs a second time.
pub(crate) fn twice<'a>(mut names: impl Iterator<Item = &'a String>) -> Option<&'a String> {
    let mut known = HashSet::new();
    names.find(|name| !known.insert(*name))
}
