//! Traces every name of a plan back to its source.
//!
//! `filter`, `select` and `group_by` each see the names that the verb before them leaves. The stages know only the
//! columns of the source, so each expression is rewritten in terms of those, and what is wrong with a name is found
//! out here, where the verb that used it is known. Every message begins with that verb, as the user wrote it.

use std::collections::HashSet;
use std::sync::Arc;

use arrow::array::ArrayRef;
use nautilus_core::physical::{Labels, OutputColumns};
use nautilus_core::plan::{AggregateCall, BinaryOp, Constant, Expr, ImageBand, Literal, Node, Plan, Window};
use nautilus_core::{Error, Result, SchemaColumn, Source, ValueType, Varies};
use nautilus_expr::ResultColumn;

/// A source node extracted from a [`Plan`], guaranteed to be one of the read verbs.
#[derive(Clone, Debug, PartialEq)]
pub enum SourceNode<'a> {
    Parquet { path: &'a str },
    Zarr { path: &'a str, missing: Option<Literal> },
    Geotiff { items: usize, bands: &'a [ImageBand], window: Window },
}

/// What a name stands for.
#[derive(Clone, Debug)]
pub enum Meaning {
    /// A value per cell, computed from the source's columns.
    Cells(Expr),
    /// One value per item, constant within a split.
    Item(ArrayRef),
    /// One value per place along a dimension.
    Axis { dimension: usize, values: ArrayRef },
    /// The place along a dimension for which the source has no column.
    Dimension(usize),
    /// The labels of a raster constant.
    Raster(Arc<Labels>),
}

/// The names that a verb leaves, and which rows.
struct Scope {
    names: Vec<(String, Meaning)>,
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
}

/// The source node that a node's rows come from.
pub fn source_of(plan: &Plan, mut at: usize) -> SourceNode<'_> {
    loop {
        match &plan.nodes[at] {
            Node::ReadParquet { path } => return SourceNode::Parquet { path },
            Node::ReadZarr { path, missing } => return SourceNode::Zarr { path, missing: *missing },
            Node::ReadGeotiff { items, bands, window } => {
                return SourceNode::Geotiff { items: *items, bands, window: *window };
            }
            Node::Filter { input, .. } | Node::Select { input, .. } | Node::GroupBy { input, .. } => at = *input,
        }
    }
}

/// The names that a plan takes from its source, each once. It needs no look at the source, because some sources have
/// to know the names before they can be opened.
pub fn used(plan: &Plan) -> Vec<String> {
    let mut found: Vec<String> = vec![];
    for output in &plan.outputs {
        let (mut at, mut names) = (Some(output.input), vec![]);
        // From the last verb to the first. A `select` hides the names of its input from what comes after it.
        while let Some(node) = at.map(|at| &plan.nodes[at]) {
            match node {
                Node::GroupBy { keys, aggregates, .. } => {
                    names = keys.iter().map(String::as_str).collect();
                    aggregates.iter().filter_map(|call| call.value.as_ref()).for_each(|expr| columns(expr, &mut names));
                }
                Node::Filter { condition, .. } => columns(condition, &mut names),
                Node::Select { columns: selected, .. } => {
                    names.clear();
                    selected.iter().for_each(|column| columns(&column.value, &mut names));
                }
                Node::ReadParquet { .. } | Node::ReadZarr { .. } | Node::ReadGeotiff { .. } => {}
            }
            at = node.input();
        }
        for name in names {
            if !found.iter().any(|known| known == name) {
                found.push(name.to_string());
            }
        }
    }
    found
}

/// Adds the names of the columns that an expression reads.
pub fn columns<'a>(expr: &'a Expr, to: &mut Vec<&'a str>) {
    match expr {
        Expr::Column(name) => to.push(name),
        Expr::Literal(_) => {}
        Expr::Cast { value, .. } | Expr::Not(value) | Expr::IsIn { value, .. } => columns(value, to),
        Expr::Binary { left, right, .. } => {
            columns(left, to);
            columns(right, to);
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

    /// The `group_by` at a node of the plan.
    pub fn grouping(&self, at: usize) -> Result<Grouping<'a>> {
        let Node::GroupBy { input, keys, aggregates } = &self.plan.nodes[at] else {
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
        Ok(Grouping { keys, aggregates, filter: scope.filter })
    }

    /// The type of each column of an output, and whether it can have missing cells after the output's filter.
    pub fn results(&self, columns: &OutputColumns) -> Result<Vec<ResultColumn>> {
        nautilus_expr::result_columns(&self.cells, &self.missing, columns)
    }

    fn scope(&self, at: usize) -> Result<Scope> {
        match &self.plan.nodes[at] {
            Node::ReadParquet { .. } | Node::ReadZarr { .. } | Node::ReadGeotiff { .. } => Ok(self.of_source()),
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
            Node::Select { input, columns, rasters } => {
                let before = self.scope(*input)?;
                let mut names = vec![];
                for column in columns {
                    let meaning = match &column.value {
                        // Only this passes on what is no value per cell.
                        Expr::Column(name) => before.find(name, "select")?.clone(),
                        value => {
                            let verb = format!("select: {}", column.name);
                            Meaning::Cells(self.translate(&before, value, "select", &verb)?)
                        }
                    };
                    names.push((column.name.clone(), meaning));
                }
                for raster in rasters {
                    let labels = self.check_raster(&raster.name, raster.constant)?;
                    names.push((raster.name.clone(), Meaning::Raster(labels)));
                }
                if let Some(name) = twice(names.iter().map(|(name, _)| name)) {
                    return Err(Error::invalid(format!("select: two columns {name}")));
                }
                Ok(Scope { names, unused: vec![], filter: before.filter })
            }
            Node::GroupBy { .. } => {
                Err(Error::unsupported("the result of group_by can only be written or collected yet"))
            }
        }
    }

    /// The source's columns, and its dimensions that have none.
    fn of_source(&self) -> Scope {
        let schema = self.source.schema();
        let meaning = |column: &SchemaColumn| match &column.varies {
            Varies::Cells => (column.name.clone(), Meaning::Cells(Expr::column(&column.name))),
            Varies::Item(values) => (column.name.clone(), Meaning::Item(values.clone())),
            Varies::Axis { dimension, values } => {
                (column.name.clone(), Meaning::Axis { dimension: *dimension, values: values.clone() })
            }
        };
        let columns = schema.columns.iter().map(meaning);
        let bare = schema.dimensions.iter().enumerate().filter(|(_, name)| schema.column(name).is_none());
        let names = columns.chain(bare.map(|(at, name)| (name.clone(), Meaning::Dimension(at))));
        Scope { names: names.collect(), unused: self.unused.clone(), filter: None }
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
            Expr::Binary { op, left, right } => Expr::Binary { op: *op, left: inner(left)?, right: inner(right)? },
            Expr::Not(value) => Expr::Not(inner(value)?),
            Expr::IsIn { value, values } => Expr::IsIn { value: inner(value)?, values: values.clone() },
        })
    }

    /// The expression that a name stands for, if it has a value per cell.
    fn cells_of(&self, name: &str, meaning: &Meaning) -> Result<Expr> {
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
fn twice<'a>(mut names: impl Iterator<Item = &'a String>) -> Option<&'a String> {
    let mut known = HashSet::new();
    names.find(|name| !known.insert(*name))
}
