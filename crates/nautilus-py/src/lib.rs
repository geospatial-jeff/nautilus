// Owner: package 2 (Python API and binding).
//! `nautilus._native`: what Python calls. A plan goes in as a JSON document with its constants, and tables come out.
//! What the run did is in the [`RecorderRegistry`] that goes in with it. [`serve`] makes the process a daemon, which
//! takes part in the runs of the processes that name its address.
//!
//! What must hold here: **no Python code runs between the start of a plan and its result.** The interpreter lock is
//! released for the whole run. The calling thread takes it back a few times a second only to look for Ctrl-C, which
//! runs no Python code unless there was one. Another Python thread can take a snapshot meanwhile, for which the threads
//! of the run do not wait.
//!
//! A daemon keeps the rule with one exception. The lock is released for as long as it serves, and its part of a run
//! calls nothing of Python. But [`serve`] is given two Python functions: one is called before the first run, the other
//! during a run each time the daemon sends what it has recorded, on a thread that neither reads nor computes.
//!
//! This is the only crate that knows Python, and the one that sets the allocator.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use arrow::array::RecordBatch;
use arrow::compute::concat_batches;
use nautilus_core::physical::Labels;
use nautilus_core::plan::Constant;
use nautilus_core::{Error, ErrorKind, Native, Result, lock};
use nautilus_engine::figures::{self, Figures, Others};
use nautilus_engine::telemetry::Tier;
use nautilus_engine::{Cluster, Daemon, Options, Security, TlsFiles};
use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::{PyMemoryError, PyNotImplementedError, PyOSError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use pyo3_arrow::PyTable;

#[global_allocator]
static ALLOCATOR: nautilus_runtime::allocator::Allocator = nautilus_runtime::allocator::Allocator;

pyo3::create_exception!(
    nautilus._native,
    WorkerCrashed,
    PyRuntimeError,
    "Another process of the run is gone or cannot be reached any more: a hard crash or a lost connection. An error \
     that a process reports itself is raised as its own exception instead."
);

/// The functions of `nautilus._native`. Their types are in `src/nautilus/_native.pyi`.
#[pymodule]
mod _native {
    #[pymodule_export]
    use super::{Raster, RecorderRegistry, WorkerCrashed, explain, healthcheck, init_logging, raster, run, serve};
}

static LOGGING_INIT: OnceLock<()> = OnceLock::new();

/// Initializes structured stderr logging once per process.
///
/// Filter precedence: explicit `level` -> `NAUTILUS_LOG` -> `RUST_LOG` -> `"warn"`.
/// Format precedence: explicit `format` -> `NAUTILUS_LOG_FORMAT` -> `"text"` (`"text"` or `"json"`).
#[pyfunction]
#[pyo3(signature = (level = None, format = None))]
fn init_logging(level: Option<&str>, format: Option<&str>) -> PyResult<()> {
    use tracing_subscriber::EnvFilter;

    let raw_filter = level
        .map(str::to_owned)
        .or_else(|| std::env::var("NAUTILUS_LOG").ok().filter(|s| !s.is_empty()))
        .or_else(|| std::env::var("RUST_LOG").ok().filter(|s| !s.is_empty()))
        .unwrap_or_else(|| "warn".to_string());

    let expanded = match raw_filter.to_ascii_lowercase().as_str() {
        "off" => "off".to_string(),
        lvl @ ("error" | "warn" | "info" | "debug" | "trace") => {
            format!("nautilus_engine={lvl},nautilus_store={lvl},nautilus_net={lvl},nautilus_runtime={lvl},warn")
        }
        _ => raw_filter,
    };
    let filter = EnvFilter::try_new(&expanded)
        .map_err(|err| PyValueError::new_err(format!("invalid log filter {expanded:?}: {err}")))?;

    let raw_format = format
        .map(str::to_owned)
        .or_else(|| std::env::var("NAUTILUS_LOG_FORMAT").ok().filter(|s| !s.is_empty()))
        .unwrap_or_else(|| "text".to_string());
    let json = match raw_format.to_ascii_lowercase().as_str() {
        "text" => false,
        "json" => true,
        other => {
            return Err(PyValueError::new_err(format!("log format: expected 'text' or 'json', got {other:?}")));
        }
    };

    LOGGING_INIT.get_or_init(|| {
        let builder = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_writer(std::io::stderr)
            .with_ansi(false)
            .with_target(true);
        let _ = if json { builder.json().try_init() } else { builder.compact().try_init() };
    });
    Ok(())
}

/// Runs a plan and returns when its outputs are complete, with the table of each output that is collected.
#[pyfunction]
#[pyo3(signature = (document, constants, threads, memory, registry, daemons = None, secret = None, tls = None))]
#[allow(clippy::too_many_arguments)]
fn run(
    py: Python<'_>,
    document: &str,
    constants: Vec<Bound<'_, PyAny>>,
    threads: Option<usize>,
    memory: Option<u64>,
    registry: &Bound<'_, RecorderRegistry>,
    daemons: Option<Vec<(String, u16)>>,
    secret: Option<Vec<u8>>,
    tls: Option<(PathBuf, PathBuf, PathBuf)>,
) -> PyResult<Vec<Option<PyTable>>> {
    let constants = constants.iter().map(constant).collect::<PyResult<Vec<_>>>()?;
    let (options, RecorderRegistry { recorders, others, cancelled }) =
        (Options { threads, memory, cache: None }, registry.get());
    let cluster = daemons.map(|daemons| Cluster { daemons, security: security(secret, tls), figures: others.clone() });
    let tables = without_lock(py, |signalled| {
        let mut cancel = || cancelled.load(Relaxed) || signalled();
        match cluster {
            Some(cluster) => nautilus_engine::run_on(document, &constants, options, &cluster, recorders, &mut cancel),
            None => nautilus_engine::run(document, &constants, options, recorders, &mut cancel),
        }
    })?;
    let table = |table: Option<RecordBatch>| {
        table
            .map(|table| {
                let schema = table.schema();
                PyTable::try_new(vec![table], schema)
            })
            .transpose()
    };
    tables.into_iter().map(table).collect()
}

/// What a run records. `src/nautilus/_native.pyi` has the contract.
#[pyclass(frozen, module = "nautilus._native")]
struct RecorderRegistry {
    recorders: Arc<nautilus_engine::RecorderRegistry>,
    /// What the daemons of the run have recorded. The engine puts the figures of each here as they arrive, and
    /// nothing in a run on one process.
    others: Arc<Others>,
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
        Ok(RecorderRegistry { recorders, others: Arc::default(), cancelled: AtomicBool::new(false) })
    }

    fn cancel(&self) {
        self.cancelled.store(true, Relaxed);
    }

    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (snapshot, local, others) = py.detach(|| {
            let snapshot = self.recorders.snapshot();
            // In the form in which the daemons send theirs, so that the same code writes the rows of every process.
            let local = Figures::of(&snapshot, "local");
            (snapshot, local, self.others.read())
        });
        let all = || std::iter::once(&local).chain(&others);
        let about = PyDict::new(py);
        about.set_item("status", snapshot.status.name())?;
        about.set_item("started_at_micros", snapshot.started_at_micros)?;
        about.set_item("wall_micros", snapshot.wall_micros)?;
        about.set_item("threads", all().map(|of| of.threads).sum::<u64>())?;
        about.set_item("cores", all().map(|of| of.cores).sum::<u64>())?;
        about.set_item("memory_limit_bytes", all().map(|of| of.memory_limit_bytes).sum::<u64>())?;
        about.set_item("outputs", snapshot.outputs)?;
        about.set_item("plan", snapshot.plan)?;
        let mut instances = Vec::new();
        for of in all() {
            for row in &of.instances {
                instances.push(describe(py, row, &of.node)?);
            }
        }
        about.set_item("instances", instances)?;
        let mut events: Vec<(_, &str)> = local.events.iter().map(|event| (event, "local")).collect();
        for of in &others {
            events.extend(of.events.iter().map(|event| (event, of.node.as_str())));
        }
        // Only with daemons: the events of one process are in this order already. Events with equal keys stay in the
        // order of their processes, because the sort is stable.
        if !others.is_empty() {
            events.sort_by_key(|(event, _)| (event.at_micros, event.seq));
        }
        let events = events.into_iter().map(|(event, node)| occurrence(py, event, node));
        about.set_item("events", events.collect::<PyResult<Vec<_>>>()?)?;
        about.set_item("events_dropped", all().map(|of| of.events_dropped).sum::<u64>())?;
        Ok(about)
    }
}

/// A row of the figures of the process `node`, in the form of `nautilus.telemetry.model.InstanceSnapshot`.
fn describe<'py>(py: Python<'py>, row: &figures::Row, node: &str) -> PyResult<Bound<'py, PyDict>> {
    let (counters, gauges, histograms) = (PyDict::new(py), PyDict::new(py), PyDict::new(py));
    for (name, labels, value) in &row.counters {
        counters.set_item(series(py, name, labels)?, value)?;
    }
    for (name, labels, [last, min, max]) in &row.gauges {
        gauges.set_item(series(py, name, labels)?, (last, min, max))?;
    }
    for (name, labels, of) in &row.histograms {
        histograms.set_item(series(py, name, labels)?, distribution(py, of)?)?;
    }
    let about = PyDict::new(py);
    about.set_item("operator_id", &row.operator_id)?;
    about.set_item("op_class", &row.op_class)?;
    about.set_item("kind", &row.kind)?;
    about.set_item("subtask_index", row.subtask_index)?;
    about.set_item("node", node)?;
    about.set_item("counters", counters)?;
    about.set_item("gauges", gauges)?;
    about.set_item("histograms", histograms)?;
    Ok(about)
}

/// What names a series in its row: the metric and the labels.
fn series<'py>(py: Python<'py>, name: &str, labels: &[(String, String)]) -> PyResult<Bound<'py, PyTuple>> {
    (name, PyTuple::new(py, labels)?).into_pyobject(py)
}

fn distribution<'py>(py: Python<'py>, of: &figures::Buckets) -> PyResult<Bound<'py, PyDict>> {
    let about = PyDict::new(py);
    about.set_item("boundaries", PyTuple::new(py, &of.boundaries)?)?;
    about.set_item("buckets", PyTuple::new(py, &of.buckets)?)?;
    about.set_item("count", of.count)?;
    about.set_item("sum", of.sum)?;
    about.set_item("min", of.min)?;
    about.set_item("max", of.max)?;
    Ok(about)
}

/// An event in the form of `nautilus.telemetry.model.EventRecord`.
fn occurrence<'py>(py: Python<'py>, event: &figures::Event, node: &str) -> PyResult<Bound<'py, PyDict>> {
    let fields = PyDict::new(py);
    for (name, value) in &event.fields {
        match value {
            figures::Field::Int(number) => fields.set_item(name, number)?,
            figures::Field::Text(text) => fields.set_item(name, text)?,
        }
    }
    let about = PyDict::new(py);
    about.set_item("seq", event.seq)?;
    about.set_item("at_micros", event.at_micros)?;
    about.set_item("operator_id", &event.operator_id)?;
    about.set_item("name", &event.name)?;
    about.set_item("node", node)?;
    about.set_item("fields", fields)?;
    Ok(about)
}

/// What the planner decides for a plan.
#[pyfunction]
#[pyo3(signature = (document, constants, threads, memory, daemons = None, secret = None, tls = None))]
#[allow(clippy::too_many_arguments)]
fn explain(
    py: Python<'_>,
    document: &str,
    constants: Vec<Bound<'_, PyAny>>,
    threads: Option<usize>,
    memory: Option<u64>,
    daemons: Option<Vec<(String, u16)>>,
    secret: Option<Vec<u8>>,
    tls: Option<(PathBuf, PathBuf, PathBuf)>,
) -> PyResult<String> {
    let constants = constants.iter().map(constant).collect::<PyResult<Vec<_>>>()?;
    let options = Options { threads, memory, cache: None };
    // Nobody reads the figures of an `explain`, which starts nothing on the daemons.
    let cluster = daemons.map(|daemons| Cluster { daemons, security: security(secret, tls), figures: Arc::default() });
    without_lock(py, |cancel| match cluster {
        Some(cluster) => nautilus_engine::explain_on(document, &constants, options, &cluster, cancel),
        None => nautilus_engine::explain_with_cancel(document, &constants, options, cancel),
    })
}

/// Serves the runs of other processes until a signal handler raises. `src/nautilus/_native.pyi` has the contract.
#[pyfunction]
#[pyo3(signature = (
    listen_host, listen_port, bind, advertise, threads, memory, cache, secret, tls, on_bound = None, data_port = 0
))]
#[allow(clippy::too_many_arguments)]
fn serve(
    py: Python<'_>,
    listen_host: String,
    listen_port: u16,
    bind: String,
    advertise: String,
    threads: Option<usize>,
    memory: Option<u64>,
    cache: Option<u64>,
    secret: Option<Vec<u8>>,
    tls: Option<(PathBuf, PathBuf, PathBuf)>,
    on_bound: Option<Py<PyAny>>,
    data_port: u16,
) -> PyResult<()> {
    // The engine calls `on_bound` and has nobody to raise to. What the function raises is kept here: it stops the
    // daemon, and is raised when the daemon has stopped.
    let raised = Arc::new(Mutex::new(None::<PyErr>));
    let daemon = Daemon {
        listen: (listen_host, listen_port),
        bind,
        data_port,
        advertise,
        options: Options { threads, memory, cache },
        security: security(secret, tls),
        on_bound: on_bound.map(|on_bound| announcer(on_bound, raised.clone())),
    };
    let outcome = without_lock(py, |signalled| {
        let mut stop = || signalled() || lock(&raised).is_some();
        nautilus_engine::serve(daemon, &mut stop)
    });
    let of_on_bound = lock(&raised).take();
    match of_on_bound {
        Some(error) => Err(error),
        None => outcome,
    }
}

/// Makes [`Daemon::on_bound`] of the Python function. What the function raises goes into `raised`.
fn announcer(on_bound: Py<PyAny>, raised: Arc<Mutex<Option<PyErr>>>) -> Box<dyn FnOnce(u16) + Send> {
    Box::new(move |port| {
        // Not `attach`: this thread is the engine's and can outlive the interpreter, and a thread that attaches to an
        // interpreter that is shutting down never comes back.
        let outcome = Python::try_attach(|py| on_bound.call1(py, (port,)).err());
        *lock(&raised) = outcome.flatten();
    })
}

/// Whether a daemon accepts connections at this address. `src/nautilus/_native.pyi` has the contract.
#[pyfunction]
#[pyo3(signature = (host, port, timeout = 2.0))]
fn healthcheck(py: Python<'_>, host: &str, port: u16, timeout: f64) -> PyResult<bool> {
    let patience = Duration::try_from_secs_f64(timeout)
        .map_err(|_| PyValueError::new_err(format!("timeout: expected seconds from 0, not {timeout}")))?;
    Ok(py.detach(|| nautilus_engine::healthcheck(host, port, patience)))
}

/// The cluster secret and the files of the certificate, the key and the CA, as the engine takes them.
fn security(secret: Option<Vec<u8>>, tls: Option<(PathBuf, PathBuf, PathBuf)>) -> Security {
    Security { secret, tls: tls.map(|(cert, key, ca)| TlsFiles { cert, key, ca }) }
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
    labels.unwrap_or_else(|| {
        Err(PyTypeError::new_err("raster: expected an array of integers (int8..int64 or uint8..uint32)"))
    })
}

/// `None` if the array has another type than `T`.
fn labels<T: Element + Native + Ord + TryFrom<i64>>(
    array: &Bound<'_, PyAny>,
    missing: Option<i64>,
) -> Option<PyResult<Raster>> {
    let buffer = PyBuffer::<T>::get(array).ok()?;
    let format = buffer.format().to_bytes();
    if format.starts_with(b">") || format.starts_with(b"!") {
        return Some(Err(PyValueError::new_err(
            "raster: big-endian arrays are not supported directly; pass native byte order",
        )));
    }
    let (&[rows, columns], Some(cells)) = (buffer.shape(), buffer.as_slice_ptr()) else {
        return Some(Err(PyValueError::new_err(
            "raster: the array must have two dimensions and be stored row by row, as numpy.ascontiguousarray makes it",
        )));
    };
    // SAFETY: the buffer is held and this thread keeps the GIL while `Labels::new` copies the cells out.
    let cells = unsafe { cells.as_ref() };
    // A missing label that the type cannot hold is in no cell.
    let labels = Labels::new(cells, [rows, columns], missing.and_then(|label| T::try_from(label).ok()));
    Some(labels.map(|labels| Raster(Arc::new(labels))).map_err(|e| exception(e.at("raster"))))
}

fn constant(value: &Bound<'_, PyAny>) -> PyResult<Constant> {
    if let Ok(raster) = value.cast::<Raster>() {
        return Ok(Constant::Raster(raster.get().0.clone()));
    }
    let (mut batches, schema) = value.extract::<PyTable>()?.into_inner();
    let table: RecordBatch = match batches.len() {
        1 => batches.swap_remove(0),
        _ => concat_batches(&schema, &batches).map_err(|e| exception(e.into()))?,
    };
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
            // Not once more after an exception: looking takes it from the interpreter, so the next look would find
            // none and lose this one.
            if signal.is_none() {
                signal = Python::attach(|py| py.check_signals()).err();
            }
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
        ErrorKind::Lost => WorkerCrashed::new_err(message),
    }
}
