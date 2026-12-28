// Owner: package 2 (Python API and binding).
//! `nautilus._native`: what Python calls. A plan goes in as a JSON document with its constants, and tables come out.
//! What the run did is in the [`RecorderRegistry`] that goes in with it.
//!
//! What must hold here: **no Python code runs between the start of a plan and its result.** The interpreter lock is
//! released for the whole run. The calling thread takes it back a few times a second only to look for Ctrl-C, which
//! runs no Python code unless there was one. Another Python thread can take a snapshot meanwhile, for which the threads
//! of the run do not wait.
//!
//! This is the only crate that knows Python, and the one that sets the allocator.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use arrow::array::RecordBatch;
use arrow::compute::concat_batches;
use nautilus_core::physical::Labels;
use nautilus_core::plan::Constant;
use nautilus_core::{Error, ErrorKind, Native, Result};
use nautilus_engine::Options;
use nautilus_engine::telemetry::{HistogramData, InstanceSnapshot, Labels as SeriesLabels, Tier, Value};
use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::{PyMemoryError, PyNotImplementedError, PyOSError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use pyo3_arrow::PyTable;

#[global_allocator]
static ALLOCATOR: nautilus_runtime::allocator::Allocator = nautilus_runtime::allocator::Allocator;

/// The functions of `nautilus._native`. Their types are in `src/nautilus/_native.pyi`.
#[pymodule]
mod _native {
    #[pymodule_export]
    use super::{Raster, RecorderRegistry, explain, raster, run};
}

/// Runs a plan and returns when its outputs are complete, with the table of each output that is collected.
#[pyfunction]
#[pyo3(signature = (document, constants, threads, memory, registry))]
fn run(
    py: Python<'_>,
    document: &str,
    constants: Vec<Bound<'_, PyAny>>,
    threads: Option<usize>,
    memory: Option<u64>,
    registry: &Bound<'_, RecorderRegistry>,
) -> PyResult<Vec<Option<PyTable>>> {
    let constants = constants.iter().map(constant).collect::<PyResult<Vec<_>>>()?;
    let (options, RecorderRegistry { recorders, cancelled }) = (Options { threads, memory }, registry.get());
    let tables = without_lock(py, |signalled| {
        let mut cancel = || cancelled.load(Relaxed) || signalled();
        nautilus_engine::run(document, &constants, options, recorders, &mut cancel)
    })?;
    let table = |table: Option<RecordBatch>| {
        table.map(|table| PyTable::try_new(vec![table.clone()], table.schema())).transpose()
    };
    tables.into_iter().map(table).collect()
}

/// What a run records. `src/nautilus/_native.pyi` has the contract.
#[pyclass(frozen, module = "nautilus._native")]
struct RecorderRegistry {
    recorders: Arc<nautilus_engine::RecorderRegistry>,
    /// Kept beside the recorders, because the engine never reads those to decide something.
    cancelled: AtomicBool,
}

#[pymethods]
impl RecorderRegistry {
    #[new]
    #[pyo3(signature = (tier = Tier::Counters as u8, event_log_capacity = nautilus_engine::EVENT_LOG_CAPACITY))]
    fn new(tier: u8, event_log_capacity: usize) -> PyResult<Self> {
        let known = Tier::from_number(tier);
        let tier = known.ok_or_else(|| PyValueError::new_err(format!("tier: expected 0 to 3, not {tier}")))?;
        let recorders = nautilus_engine::RecorderRegistry::new(tier, event_log_capacity);
        Ok(RecorderRegistry { recorders, cancelled: AtomicBool::new(false) })
    }

    fn cancel(&self) {
        self.cancelled.store(true, Relaxed);
    }

    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let snapshot = py.detach(|| self.recorders.snapshot());
        let about = PyDict::new(py);
        about.set_item("status", snapshot.status.name())?;
        about.set_item("started_at_micros", snapshot.started_at_micros)?;
        about.set_item("wall_micros", snapshot.wall_micros)?;
        about.set_item("threads", snapshot.threads)?;
        about.set_item("cores", snapshot.cores)?;
        about.set_item("memory_limit_bytes", snapshot.memory_limit_bytes)?;
        about.set_item("outputs", snapshot.outputs)?;
        about.set_item("plan", snapshot.plan)?;
        let instances = snapshot.instances.iter().map(|instance| describe(py, instance));
        about.set_item("instances", instances.collect::<PyResult<Vec<_>>>()?)?;
        let events = snapshot.events.into_iter().map(|event| {
            let fields = PyDict::new(py);
            for (name, value) in event.fields {
                match value {
                    Value::Number(number) => fields.set_item(name, number)?,
                    Value::Text(text) => fields.set_item(name, text)?,
                }
            }
            let about = PyDict::new(py);
            about.set_item("seq", event.seq)?;
            about.set_item("at_micros", event.at_micros)?;
            about.set_item("operator_id", event.operator_id)?;
            about.set_item("name", event.name)?;
            about.set_item("fields", fields)?;
            Ok(about)
        });
        about.set_item("events", events.collect::<PyResult<Vec<_>>>()?)?;
        about.set_item("events_dropped", snapshot.events_dropped)?;
        Ok(about)
    }
}

/// The recorder of one instance, in the form of `nautilus.telemetry.model.InstanceSnapshot`.
fn describe<'py>(py: Python<'py>, instance: &InstanceSnapshot) -> PyResult<Bound<'py, PyDict>> {
    let key = |name: &'static str, labels: &SeriesLabels| (name, PyTuple::new(py, labels)?).into_pyobject(py);
    let (counters, gauges, histograms) = (PyDict::new(py), PyDict::new(py), PyDict::new(py));
    for (name, labels, value) in &instance.counters {
        counters.set_item(key(name, labels)?, value)?;
    }
    for (name, labels, of) in &instance.gauges {
        gauges.set_item(key(name, labels)?, (of.last, of.min, of.max))?;
    }
    for (name, labels, of) in &instance.histograms {
        histograms.set_item(key(name, labels)?, distribution(py, of)?)?;
    }
    let about = PyDict::new(py);
    about.set_item("operator_id", instance.operator_id)?;
    about.set_item("op_class", instance.op_class)?;
    about.set_item("kind", instance.kind)?;
    about.set_item("subtask_index", instance.subtask_index)?;
    // The engine runs in one process, whose name this is on `main` too.
    about.set_item("node", "local")?;
    about.set_item("counters", counters)?;
    about.set_item("gauges", gauges)?;
    about.set_item("histograms", histograms)?;
    Ok(about)
}

fn distribution<'py>(py: Python<'py>, of: &HistogramData) -> PyResult<Bound<'py, PyDict>> {
    let about = PyDict::new(py);
    about.set_item("boundaries", PyTuple::new(py, of.boundaries)?)?;
    about.set_item("buckets", PyTuple::new(py, &of.buckets)?)?;
    about.set_item("count", of.count)?;
    about.set_item("sum", of.sum)?;
    about.set_item("min", of.min)?;
    about.set_item("max", of.max)?;
    Ok(about)
}

/// What the planner decides for a plan.
#[pyfunction]
#[pyo3(signature = (document, constants, threads, memory))]
fn explain(
    py: Python<'_>,
    document: &str,
    constants: Vec<Bound<'_, PyAny>>,
    threads: Option<usize>,
    memory: Option<u64>,
) -> PyResult<String> {
    let constants = constants.iter().map(constant).collect::<PyResult<Vec<_>>>()?;
    let options = Options { threads, memory };
    without_lock(py, |cancel| nautilus_engine::explain_with_cancel(document, &constants, options, cancel))
}

/// A raster of labels in the engine's form. It holds no reference to the array it was made from.
#[pyclass(frozen, module = "nautilus._native")]
struct Raster(Arc<Labels>);

#[pymethods]
impl Raster {
    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.0.shape[0], self.0.shape[1])
    }
    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// Makes a [`Raster`] from an array of integers with two dimensions. `src/nautilus/_native.pyi` has the contract.
#[pyfunction]
#[pyo3(signature = (array, *, missing = None))]
fn raster(array: &Bound<'_, PyAny>, missing: Option<i64>) -> PyResult<Raster> {
    let labels = labels::<i32>(array, missing)
        .or_else(|| labels::<i64>(array, missing))
        .or_else(|| labels::<i16>(array, missing))
        .or_else(|| labels::<i8>(array, missing))
        .or_else(|| labels::<u8>(array, missing))
        .or_else(|| labels::<u16>(array, missing))
        .or_else(|| labels::<u32>(array, missing));
    labels.unwrap_or_else(|| Err(PyTypeError::new_err("raster: expected an array of integers of at most 64 bits")))
}

/// `None` if the array has another type than `T`.
fn labels<T: Element + Native + Ord + TryFrom<i64>>(
    array: &Bound<'_, PyAny>,
    missing: Option<i64>,
) -> Option<PyResult<Raster>> {
    let buffer = PyBuffer::<T>::get(array).ok()?;
    let (&[rows, columns], Some(cells)) = (buffer.shape(), buffer.as_slice_ptr()) else {
        return Some(Err(PyValueError::new_err(
            "raster: the array must have two dimensions and be stored row by row, as numpy.ascontiguousarray makes it",
        )));
    };
    // SAFETY: the buffer is held and this thread keeps the interpreter lock, so nothing writes to the array.
    let cells = unsafe { cells.as_ref() };
    // A missing label that the type cannot hold is in no cell.
    let labels = Labels::new(cells, [rows, columns], missing.and_then(|label| T::try_from(label).ok()));
    Some(labels.map(|labels| Raster(Arc::new(labels))).map_err(|e| exception(e.at("raster"))))
}

fn constant(value: &Bound<'_, PyAny>) -> PyResult<Constant> {
    if let Ok(raster) = value.cast::<Raster>() {
        return Ok(Constant::Raster(raster.get().0.clone()));
    }
    let (batches, schema) = value.extract::<PyTable>()?.into_inner();
    let table: RecordBatch = concat_batches(&schema, &batches).map_err(|e| exception(e.into()))?;
    Ok(Constant::Table(table))
}

/// Runs `work` without the interpreter lock, and tells it to stop when a signal handler has raised an exception.
fn without_lock<T: Send>(
    py: Python<'_>,
    work: impl FnOnce(&mut dyn FnMut() -> bool) -> Result<T> + Send,
) -> PyResult<T> {
    let (outcome, signal) = py.detach(|| {
        let mut signal = None;
        let outcome = work(&mut || {
            signal = Python::attach(|py| py.check_signals()).err();
            signal.is_some()
        });
        (outcome, signal)
    });
    // What the user's signal handler raised, usually KeyboardInterrupt, says more than that the run was cancelled.
    if let Some(raised) = signal {
        return Err(raised);
    }
    outcome.map_err(exception)
}

fn exception(error: Error) -> PyErr {
    let message = error.message;
    match error.kind {
        ErrorKind::Invalid | ErrorKind::Data => PyValueError::new_err(message),
        ErrorKind::Unsupported => PyNotImplementedError::new_err(message),
        ErrorKind::Io => PyOSError::new_err(message),
        ErrorKind::Memory => PyMemoryError::new_err(message),
        ErrorKind::Cancelled | ErrorKind::Internal => PyRuntimeError::new_err(message),
    }
}
