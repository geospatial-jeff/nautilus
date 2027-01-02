//! The figures of one process of a run, in a form that can be sent to another.
//!
//! A [`Snapshot`] names its series with `&'static str`, which only the process that recorded them has. [`Figures`] has
//! the same content with every name owned, and the name of the process it comes from, the *node*. A worker daemon
//! sends its figures to the calling process as JSON, and that process keeps the latest of each in [`Others`], so that
//! one report can show the rows of all processes.
//!
//! What must hold here:
//!
//! - **Reading [`Others`] waits for nobody.** Its lock is held for one copy or one replacement, never while anything
//!   is sent or received. A snapshot of the run is taken from any thread at any time, and this is part of it.

use std::sync::Mutex;

use nautilus_core::lock;
use nautilus_core::telemetry::{EventRecord, InstanceSnapshot, Labels, Value};
use nautilus_runtime::Snapshot;
use serde::{Deserialize, Serialize};

/// The labels of a series as pairs of a label and its value, in the order of the labels.
pub type Pairs = Vec<(String, String)>;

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
    /// As [`Snapshot::instances`].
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
    pub fn set(&self, worker: usize, figures: Figures) {
        let mut latest = lock(&self.latest);
        if latest.len() <= worker {
            latest.resize_with(worker + 1, || None);
        }
        latest[worker] = Some(figures);
    }

    /// Those that have arrived, in worker order.
    pub fn read(&self) -> Vec<Figures> {
        lock(&self.latest).iter().flatten().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use nautilus_core::telemetry::{GaugeData, HistogramData};
    use nautilus_runtime::Status;

    use super::*;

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
