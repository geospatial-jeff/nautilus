//! The figures of one process of a run, in a form that can be sent to another.
//!
//! A [`Snapshot`] names its series with `&'static str`, which only the process that recorded them has. [`Figures`] has
//! the same content with every name owned, and the name of the process it comes from, the *node*. A worker daemon
//! sends its figures to the calling process as JSON, and that process keeps the latest of each in [`Others`], so that
//! one report can show the rows of all processes.
//!
//! What must hold here:
//!
//! - **The JSON of a [`Row`] is a contract with Python.** `nautilus.telemetry.system` writes the hardware row of a
//!   daemon with these keys, and [`Figures::add_row`] reads it. A key that changes here changes there.
//! - **Reading [`Others`] waits for nobody.** Its lock is held for one copy, or for one replacement and the few
//!   comparisons of [`Others::set`], never while anything is sent or received. A snapshot of the run is taken from
//!   any thread at any time, and this is part of it.

use std::sync::{Mutex, MutexGuard, PoisonError};

use nautilus_core::telemetry::{EventRecord, InstanceSnapshot, Labels, Value};
use nautilus_core::{Error, Result};
use nautilus_runtime::Snapshot;
use serde::{Deserialize, Serialize};

/// The labels of a series as pairs of a label and its value, in the order of the labels.
pub type Pairs = Vec<(String, String)>;

/// The kind of a hardware row, which is the only kind of row that [`Figures::add_row`] gets.
const HARDWARE: &str = "process";

/// A snapshot with every name owned, and the node it comes from.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Figures {
    /// The name of the process: `local` for the one that called the run, `worker-<id>@<host>` for a daemon.
    pub node: String,
    /// [`Status::name`](nautilus_runtime::Status::name) of that process's part of the run.
    pub status: String,
    /// Its compute threads.
    pub threads: u64,
    /// The cores that it may use.
    pub cores: u64,
    /// Its memory limit.
    pub memory_limit_bytes: u64,
    /// As [`Snapshot::instances`], and after them the rows that [`Figures::add_row`] has added.
    pub instances: Vec<Row>,
    /// Oldest first. `seq` and `at_micros` are those of the log and of the clock of that process.
    pub events: Vec<Event>,
    /// Events that its log had no room for.
    pub events_dropped: u64,
}

/// All that one recorder has, as [`InstanceSnapshot`] with owned names.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[allow(missing_docs)]
pub struct Row {
    pub operator_id: String,
    pub op_class: String,
    pub kind: String,
    pub subtask_index: u64,
    /// By name and labels.
    #[serde(default)]
    pub counters: Vec<(String, Pairs, u64)>,
    /// By name and labels: the last, the lowest and the highest level.
    #[serde(default)]
    pub gauges: Vec<(String, Pairs, [u64; 3])>,
    /// By name and labels.
    #[serde(default)]
    pub histograms: Vec<(String, Pairs, Buckets)>,
}

/// A histogram, as [`HistogramData`](nautilus_core::telemetry::HistogramData) with owned edges.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[allow(missing_docs)]
pub struct Buckets {
    pub boundaries: Vec<u64>,
    pub buckets: Vec<u64>,
    pub count: u64,
    pub sum: u64,
    pub min: u64,
    pub max: u64,
}

/// An event, as [`EventRecord`] with owned names.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[allow(missing_docs)]
pub struct Event {
    pub seq: u64,
    pub at_micros: u64,
    pub operator_id: String,
    pub name: String,
    pub fields: Vec<(String, Field)>,
}

/// A field of an event. In JSON it is the number or the text itself.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
#[allow(missing_docs)]
pub enum Field {
    Int(u64),
    Text(String),
}

impl Figures {
    /// The figures of a snapshot, under the name of the process that took it.
    pub fn of(snapshot: &Snapshot, node: &str) -> Figures {
        Figures {
            node: node.to_string(),
            status: snapshot.status.name().to_string(),
            threads: snapshot.threads as u64,
            cores: snapshot.cores as u64,
            memory_limit_bytes: snapshot.memory_limit_bytes,
            instances: snapshot.instances.iter().map(row).collect(),
            events: snapshot.events.iter().map(event).collect(),
            events_dropped: snapshot.events_dropped,
        }
    }

    /// The figures as JSON, for [`Figures::from_json`] in another process.
    pub fn to_json(&self) -> String {
        // Numbers, texts and lists of them: nothing in it that JSON cannot hold.
        serde_json::to_string(self).expect("figures are numbers and texts")
    }

    /// Reads what [`Figures::to_json`] wrote. An error of kind `Internal` if the text is something else: only another
    /// process of the same engine writes it.
    pub fn from_json(text: &str) -> Result<Figures> {
        serde_json::from_str(text).map_err(|e| Error::internal(format!("the figures of another process: {e}")))
    }

    /// Adds a row that was made elsewhere (the hardware row of a daemon's Python sampler), given as the JSON of a
    /// [`Row`]. A text that is no row is ignored.
    ///
    /// Figures without rows stay without: they are those of a run that records nothing, of which a report shows
    /// nothing either.
    pub fn add_row(&mut self, row: &str) {
        if self.instances.is_empty() {
            return;
        }
        self.instances.extend(serde_json::from_str::<Row>(row).ok());
    }
}

fn pairs(labels: &Labels) -> Pairs {
    labels.iter().map(|(label, value)| (label.to_string(), value.clone())).collect()
}

fn row(of: &InstanceSnapshot) -> Row {
    let counters = of.counters.iter().map(|(name, labels, value)| (name.to_string(), pairs(labels), *value));
    let gauges = of
        .gauges
        .iter()
        .map(|(name, labels, level)| (name.to_string(), pairs(labels), [level.last, level.min, level.max]));
    let histograms = of.histograms.iter().map(|(name, labels, data)| {
        let buckets = Buckets {
            boundaries: data.boundaries.to_vec(),
            buckets: data.buckets.clone(),
            count: data.count,
            sum: data.sum,
            min: data.min,
            max: data.max,
        };
        (name.to_string(), pairs(labels), buckets)
    });
    Row {
        operator_id: of.operator_id.to_string(),
        op_class: of.op_class.to_string(),
        kind: of.kind.to_string(),
        subtask_index: of.subtask_index as u64,
        counters: counters.collect(),
        gauges: gauges.collect(),
        histograms: histograms.collect(),
    }
}

fn event(of: &EventRecord) -> Event {
    let field = |(name, value): &(&'static str, Value)| {
        let value = match value {
            Value::Number(number) => Field::Int(*number),
            Value::Text(text) => Field::Text(text.clone()),
        };
        (name.to_string(), value)
    };
    Event {
        seq: of.seq,
        at_micros: of.at_micros,
        operator_id: of.operator_id.to_string(),
        name: of.name.to_string(),
        fields: of.fields.iter().map(field).collect(),
    }
}

/// The latest figures of the other processes of a run, by worker (roster index). The caller's engine writes them
/// as they arrive; whoever reads the figures of the run reads them at any time without waiting.
#[derive(Debug, Default)]
pub struct Others {
    latest: Mutex<Vec<Option<Figures>>>,
}

impl Others {
    /// Puts the figures of a worker in the place of those it sent before.
    ///
    /// A hardware row keeps the last level of each gauge, and gets the lowest and the highest of the last levels that
    /// have arrived here. Those that it came with are not of this run: the sampler of a daemon lives as long as the
    /// daemon, so they can be from a run before.
    pub fn set(&self, worker: usize, mut figures: Figures) {
        let mut latest = self.lock();
        if latest.len() <= worker {
            latest.resize_with(worker + 1, || None);
        }
        let before = latest[worker].as_ref();
        for row in figures.instances.iter_mut().filter(|row| row.kind == HARDWARE) {
            let is_same = |of: &&Row| of.kind == HARDWARE && of.subtask_index == row.subtask_index;
            let known = before.and_then(|before| before.instances.iter().find(is_same));
            for (name, labels, level) in &mut row.gauges {
                let last = level[0];
                let found = known.and_then(|of| of.gauges.iter().find(|(n, l, _)| *n == *name && *l == *labels));
                *level = match found {
                    Some((.., [_, lowest, highest])) => [last, last.min(*lowest), last.max(*highest)],
                    // The first level of this gauge in this run.
                    None => [last; 3],
                };
            }
        }
        latest[worker] = Some(figures);
    }

    /// Those that have arrived, in worker order.
    pub fn read(&self) -> Vec<Figures> {
        self.lock().iter().flatten().cloned().collect()
    }

    fn lock(&self) -> MutexGuard<'_, Vec<Option<Figures>>> {
        self.latest.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use nautilus_core::telemetry::{GaugeData, HistogramData};
    use nautilus_runtime::Status;

    use super::*;

    /// What `nautilus.telemetry.system.SystemSampler.row_json` writes.
    const SAMPLED: &str = r#"{"operator_id": "process", "op_class": "SystemSampler", "kind": "process",
        "subtask_index": 0, "counters": [], "gauges": [["process.rss_bytes", [], [300, 100, 400]]], "histograms": []}"#;

    fn snapshot() -> Snapshot {
        let scan = InstanceSnapshot {
            operator_id: "scan",
            op_class: "Scan",
            kind: "source",
            subtask_index: 1,
            counters: vec![("output.rows_kept", vec![("output", "0".to_string())], 7)],
            gauges: vec![("state.bytes", vec![], GaugeData { last: 1, min: 0, max: 4 })],
            histograms: vec![(
                "operator.batch_rows",
                vec![],
                HistogramData { boundaries: &[1, 2], buckets: vec![0, 1, 0], count: 1, sum: 2, min: 2, max: 2 },
            )],
        };
        let closed = EventRecord {
            seq: 3,
            at_micros: 99,
            operator_id: "state",
            name: "group.closed",
            fields: vec![("group", Value::Number(5)), ("key", Value::Text("month=7".to_string()))],
        };
        Snapshot {
            status: Status::Running,
            threads: 4,
            cores: 8,
            memory_limit_bytes: 1 << 30,
            instances: vec![scan],
            events: vec![closed],
            events_dropped: 2,
            ..Snapshot::default()
        }
    }

    #[test]
    fn figures_have_what_the_snapshot_has_under_owned_names() {
        let figures = Figures::of(&snapshot(), "worker-1@b");
        assert_eq!((figures.node.as_str(), figures.status.as_str()), ("worker-1@b", "running"));
        assert_eq!((figures.threads, figures.cores, figures.memory_limit_bytes), (4, 8, 1 << 30));
        assert_eq!(figures.events_dropped, 2);
        let scan = &figures.instances[0];
        assert_eq!((scan.operator_id.as_str(), scan.op_class.as_str(), scan.kind.as_str()), ("scan", "Scan", "source"));
        assert_eq!(scan.subtask_index, 1);
        let output = vec![("output".to_string(), "0".to_string())];
        assert_eq!(scan.counters, [("output.rows_kept".to_string(), output, 7)]);
        assert_eq!(scan.gauges, [("state.bytes".to_string(), vec![], [1, 0, 4])]);
        let rows = Buckets { boundaries: vec![1, 2], buckets: vec![0, 1, 0], count: 1, sum: 2, min: 2, max: 2 };
        assert_eq!(scan.histograms, [("operator.batch_rows".to_string(), vec![], rows)]);
        let closed = &figures.events[0];
        assert_eq!((closed.seq, closed.at_micros), (3, 99));
        assert_eq!((closed.operator_id.as_str(), closed.name.as_str()), ("state", "group.closed"));
        let fields = [("group".to_string(), Field::Int(5)), ("key".to_string(), Field::Text("month=7".to_string()))];
        assert_eq!(closed.fields, fields);
    }

    #[test]
    fn figures_cross_as_json() {
        let figures = Figures::of(&snapshot(), "worker-0@a");
        let text = figures.to_json();
        assert_eq!(Figures::from_json(&text).unwrap(), figures);
        // A field of an event is the number or the text itself, so a reader in another language needs no tag.
        assert!(text.contains(r#"["group",5]"#) && text.contains(r#"["key","month=7"]"#), "{text}");
        let error = Figures::from_json("{}").unwrap_err();
        assert_eq!(error.kind, nautilus_core::ErrorKind::Internal);
    }

    #[test]
    fn a_row_from_elsewhere_is_added_and_a_text_that_is_none_is_ignored() {
        let mut figures = Figures::of(&snapshot(), "worker-0@a");
        figures.add_row("no row");
        figures.add_row(r#"{"operator_id": "process"}"#);
        // A level with a fraction is no row either: every figure of the engine is a whole number.
        figures.add_row(&SAMPLED.replace("300", "300.5"));
        assert_eq!(figures.instances.len(), 1);
        figures.add_row(SAMPLED);
        let process = &figures.instances[1];
        assert_eq!((process.operator_id.as_str(), process.kind.as_str()), ("process", "process"));
        assert_eq!(process.gauges, [("process.rss_bytes".to_string(), vec![], [300, 100, 400])]);
        // The lists may be left out by whoever has nothing for them.
        let gauges_only = r#"{"operator_id": "process", "op_class": "SystemSampler", "kind": "process",
            "subtask_index": 0, "gauges": []}"#;
        figures.add_row(gauges_only);
        assert_eq!(figures.instances.len(), 3);
    }

    #[test]
    fn figures_of_a_run_that_records_nothing_get_no_row() {
        let mut figures = Figures::of(&Snapshot::default(), "worker-0@a");
        figures.add_row(SAMPLED);
        assert!(figures.instances.is_empty());
    }

    #[test]
    fn a_hardware_row_gets_the_extremes_of_the_levels_that_arrived() {
        let others = Others::default();
        // The sampler of the daemon has seen 100 and 400, in a run before this one.
        let arrives = |last: u64| {
            let mut figures = Figures::of(&snapshot(), "worker-0@a");
            figures.add_row(&SAMPLED.replace("300", &last.to_string()));
            others.set(0, figures);
            let rows = others.read().remove(0).instances;
            (rows[0].gauges[0].2, rows[1].gauges[0].2)
        };
        // The row of the scan stays as the daemon recorded it.
        assert_eq!(arrives(300), ([1, 0, 4], [300, 300, 300]));
        assert_eq!(arrives(250), ([1, 0, 4], [250, 250, 300]));
        assert_eq!(arrives(350), ([1, 0, 4], [350, 250, 350]));
    }

    #[test]
    fn the_latest_figures_of_each_worker_are_read_in_worker_order() {
        let others = Others::default();
        assert!(others.read().is_empty());
        let of = |node: &str, threads: u64| Figures { threads, ..Figures::of(&Snapshot::default(), node) };
        others.set(2, of("worker-2@c", 1));
        others.set(0, of("worker-0@a", 1));
        others.set(2, of("worker-2@c", 5));
        let read: Vec<_> = others.read().into_iter().map(|figures| (figures.node, figures.threads)).collect();
        assert_eq!(read, [("worker-0@a".to_string(), 1), ("worker-2@c".to_string(), 5)]);
    }
}
