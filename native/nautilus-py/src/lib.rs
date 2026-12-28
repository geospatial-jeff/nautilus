// Owner: package 2 (Python API and binding).
//! `nautilus._native`: what Python calls. A plan goes in as a JSON document with its constants, tables and a report
//! come out.
//!
//! What must hold here: **no Python code runs between the start of a plan and its result.** The interpreter lock is
//! released for the whole run. The calling thread takes it back a few times a second only to look for Ctrl-C, which
//! runs no Python code unless there was one.
//!
//! This is the only crate that knows Python, and the one that sets the allocator.

use std::sync::Arc;

use arrow::array::RecordBatch;
use arrow::compute::concat_batches;
use nautilus_core::physical::Labels;
use nautilus_core::plan::Constant;
use nautilus_core::{Error, ErrorKind, Native, Result};
use nautilus_engine::{Options, Report};
use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::{PyMemoryError, PyNotImplementedError, PyOSError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_arrow::PyTable;

#[global_allocator]
static ALLOCATOR: nautilus_runtime::allocator::Allocator = nautilus_runtime::allocator::Allocator;

/// The functions of `nautilus._native`. Their types are in `src/nautilus/_native.pyi`.
#[pymodule]
mod _native {
    #[pymodule_export]
    use super::{Raster, explain, hand_built, raster, run};
}

/// The table per output, and the report.
type Outcome<'py> = (Vec<Option<PyTable>>, Bound<'py, PyDict>);

/// Runs a plan and returns when its outputs are complete.
#[pyfunction]
#[pyo3(signature = (document, constants, threads, memory))]
fn run<'py>(
    py: Python<'py>,
    document: &str,
    constants: Vec<Bound<'py, PyAny>>,
    threads: Option<usize>,
    memory: Option<u64>,
) -> PyResult<Outcome<'py>> {
    let constants = constants.iter().map(constant).collect::<PyResult<Vec<_>>>()?;
    let options = Options { threads, memory };
    finish(py, |cancel| nautilus_engine::run(document, &constants, options, cancel))
}

/// Runs a plan that is written by hand in `nautilus-engine/src/hand_built.rs`.
#[pyfunction]
#[pyo3(signature = (job, arguments, constants, threads, memory))]
fn hand_built<'py>(
    py: Python<'py>,
    job: &str,
    arguments: &str,
    constants: Vec<Bound<'py, PyAny>>,
    threads: Option<usize>,
    memory: Option<u64>,
) -> PyResult<Outcome<'py>> {
    let constants = constants.iter().map(constant).collect::<PyResult<Vec<_>>>()?;
    let options = Options { threads, memory };
    finish(py, |cancel| nautilus_engine::run_hand_built(job, arguments, &constants, options, cancel))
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
    py.detach(|| nautilus_engine::explain(document, &constants, options)).map_err(exception)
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

/// Runs `work` without the interpreter lock and turns what it returns into Python objects.
fn finish<'py>(
    py: Python<'py>,
    work: impl FnOnce(&mut dyn FnMut() -> bool) -> Result<Report> + Send,
) -> PyResult<Outcome<'py>> {
    let (report, signal) = py.detach(|| {
        let mut signal = None;
        let report = work(&mut || {
            signal = Python::attach(|py| py.check_signals()).err();
            signal.is_some()
        });
        (report, signal)
    });
    // What the user's signal handler raised, usually KeyboardInterrupt, says more than that the run was cancelled.
    if let Some(raised) = signal {
        return Err(raised);
    }
    let report = report.map_err(exception)?;
    let about = describe(py, &report)?;
    let table = |table: Option<RecordBatch>| {
        table.map(|table| PyTable::try_new(vec![table.clone()], table.schema())).transpose()
    };
    Ok((report.tables.into_iter().map(table).collect::<PyResult<_>>()?, about))
}

fn describe<'py>(py: Python<'py>, report: &Report) -> PyResult<Bound<'py, PyDict>> {
    let about = PyDict::new(py);
    about.set_item("seconds", report.seconds)?;
    about.set_item("splits", report.splits)?;
    about.set_item("advances", report.advances)?;
    about.set_item("waited_for_memory_seconds", report.waited_for_memory_seconds)?;
    about.set_item("requests", report.requests)?;
    about.set_item("bytes_read", report.bytes_read)?;
    about.set_item("peak_paid_bytes", report.peak_paid_bytes)?;
    about.set_item("peak_live_bytes", report.peak_live_bytes)?;
    about.set_item("peak_resident_bytes", report.peak_resident_bytes)?;
    about.set_item("unreturned_bytes", report.unreturned_bytes)?;
    let stages = PyDict::new(py);
    for stage in &report.stages {
        stages.set_item(stage.name, stage.busy_seconds)?;
    }
    about.set_item("busy_seconds", stages)?;
    Ok(about)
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
