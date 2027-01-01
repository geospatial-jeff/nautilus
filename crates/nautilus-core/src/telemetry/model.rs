//! The instruments that a run writes, and the plain values that a reader gets of them.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use super::Tier;

/// Edges for durations in microseconds, from 1 µs to about 1 s.
pub const DURATION_US_BUCKETS: &[u64] =
    &[1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131_072, 262_144, 1_048_576];

/// Edges for the rows of a payload. The largest are there because a split has millions of rows.
pub const ROWS_BUCKETS: &[u64] =
    &[1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096, 16384, 65536, 262_144, 1_048_576, 4_194_304, 16_777_216];

/// A number that only grows.
#[derive(Debug, Default)]
pub struct Counter(AtomicU64);

impl Counter {
    /// Adds `n`.
    pub fn add(&self, n: u64) {
        self.0.fetch_add(n, Relaxed);
    }
    /// What was added so far.
    pub fn value(&self) -> u64 {
        self.0.load(Relaxed)
    }
}

/// A level that moves up and down, with the lowest and the highest it was at.
#[derive(Debug)]
pub struct Gauge {
    last: AtomicU64,
    /// `u64::MAX` until something was written.
    min: AtomicU64,
    max: AtomicU64,
}

impl Default for Gauge {
    fn default() -> Self {
        Gauge { last: AtomicU64::new(0), min: AtomicU64::new(u64::MAX), max: AtomicU64::new(0) }
    }
}

impl Gauge {
    /// Sets the level. For a gauge with one writer.
    pub fn set(&self, level: u64) {
        self.last.store(level, Relaxed);
        self.saw(level);
    }
    /// Raises the level, for a gauge that several threads write.
    pub fn add(&self, n: u64) {
        self.saw(self.last.fetch_add(n, Relaxed) + n);
    }
    /// Lowers the level by what was added before.
    pub fn sub(&self, n: u64) {
        self.saw(self.last.fetch_sub(n, Relaxed) - n);
    }
    /// The level now.
    pub fn value(&self) -> u64 {
        self.last.load(Relaxed)
    }
    fn saw(&self, level: u64) {
        // Loads first, because a store takes the cache line from the other writers, and a new extreme is rare.
        if level < self.min.load(Relaxed) {
            self.min.fetch_min(level, Relaxed);
        }
        if level > self.max.load(Relaxed) {
            self.max.fetch_max(level, Relaxed);
        }
    }
    /// `None` if nothing was written.
    pub fn data(&self) -> Option<GaugeData> {
        let (last, min, max) = (self.value(), self.min.load(Relaxed), self.max.load(Relaxed));
        (min != u64::MAX).then_some(GaugeData { last, min, max })
    }
}

/// What a reader gets of a [`Gauge`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(missing_docs)]
pub struct GaugeData {
    pub last: u64,
    pub min: u64,
    pub max: u64,
}

/// How often a number fell between which edges.
#[derive(Debug)]
pub struct Histogram {
    boundaries: &'static [u64],
    buckets: Box<[AtomicU64]>,
    sum: AtomicU64,
    min: AtomicU64,
    max: AtomicU64,
}

impl Histogram {
    /// One with these edges, which must rise.
    pub fn new(boundaries: &'static [u64]) -> Self {
        Histogram {
            boundaries,
            buckets: (0..=boundaries.len()).map(|_| AtomicU64::new(0)).collect(),
            sum: AtomicU64::new(0),
            min: AtomicU64::new(u64::MAX),
            max: AtomicU64::new(0),
        }
    }
    /// Counts `value`. One that equals an edge falls into the bucket below it.
    pub fn observe(&self, value: u64) {
        self.min.fetch_min(value, Relaxed);
        self.max.fetch_max(value, Relaxed);
        self.sum.fetch_add(value, Relaxed);
        self.buckets[self.boundaries.partition_point(|edge| *edge < value)].fetch_add(1, Relaxed);
    }
    /// `None` if nothing was observed.
    pub fn data(&self) -> Option<HistogramData> {
        let buckets: Vec<_> = self.buckets.iter().map(|bucket| bucket.load(Relaxed)).collect();
        // Not a number of its own: a snapshot in the middle of `observe` would then have another sum of its buckets.
        let count = buckets.iter().sum();
        (count > 0).then(|| HistogramData {
            boundaries: self.boundaries,
            buckets,
            count,
            sum: self.sum.load(Relaxed),
            min: self.min.load(Relaxed),
            max: self.max.load(Relaxed),
        })
    }
}

/// What a reader gets of a [`Histogram`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HistogramData {
    /// The edges. Each belongs to the bucket below it.
    pub boundaries: &'static [u64],
    /// One more than edges; the last counts what is above all of them.
    pub buckets: Vec<u64>,
    /// The sum of `buckets`.
    pub count: u64,
    /// Of all that was observed.
    pub sum: u64,
    /// The smallest that was observed.
    pub min: u64,
    /// The largest that was observed.
    pub max: u64,
}

/// What tells series of one name apart: pairs of a label and its value, sorted by the label.
pub type Labels = Vec<(&'static str, String)>;

/// All that one recorder has, at one moment.
#[derive(Clone, Debug, Default)]
pub struct InstanceSnapshot {
    /// The name of the stage, or `run`, `store` or `transport`.
    pub operator_id: &'static str,
    /// What does the work, as the code calls it.
    pub op_class: &'static str,
    /// `source`, `one_input` or `sink` for a stage; else the same as `operator_id`.
    pub kind: &'static str,
    /// The number of the instance in its stage.
    pub subtask_index: usize,
    /// By name and labels.
    pub counters: Vec<(&'static str, Labels, u64)>,
    /// By name and labels.
    pub gauges: Vec<(&'static str, Labels, GaugeData)>,
    /// By name and labels.
    pub histograms: Vec<(&'static str, Labels, HistogramData)>,
}

impl InstanceSnapshot {
    /// Adds a counter that is there from the start.
    pub fn count(&mut self, name: &'static str, value: u64) {
        self.counters.push((name, vec![], value));
    }
    /// Adds a counter with labels, also while it is 0. The labels must be in the order of their names.
    pub fn count_with(&mut self, name: &'static str, labels: &[(&'static str, &str)], value: u64) {
        self.counters.push((name, owned(labels), value));
    }
    /// Adds a counter that is left out as long as it is 0, because not every recorder has a use for it.
    pub fn count_if_any(&mut self, name: &'static str, labels: &[(&'static str, &str)], value: u64) {
        if value > 0 {
            self.counters.push((name, owned(labels), value));
        }
    }
    /// Adds a gauge if something was written to it.
    pub fn level(&mut self, name: &'static str, labels: &[(&'static str, &str)], gauge: Option<GaugeData>) {
        self.gauges.extend(gauge.map(|data| (name, owned(labels), data)));
    }
    /// Adds a histogram if something was observed.
    pub fn distribution(&mut self, name: &'static str, histogram: &Histogram) {
        self.histograms.extend(histogram.data().map(|data| (name, vec![], data)));
    }
}

fn owned(labels: &[(&'static str, &str)]) -> Labels {
    labels.iter().map(|(label, value)| (*label, value.to_string())).collect()
}

/// A field of an event.
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(missing_docs)]
pub enum Value {
    Number(u64),
    Text(String),
}
impl From<u64> for Value {
    fn from(number: u64) -> Self {
        Value::Number(number)
    }
}
impl From<usize> for Value {
    fn from(number: usize) -> Self {
        Value::Number(number as u64)
    }
}
impl From<&str> for Value {
    fn from(text: &str) -> Self {
        Value::Text(text.to_string())
    }
}
impl From<String> for Value {
    fn from(text: String) -> Self {
        Value::Text(text)
    }
}

/// Something that happened at one moment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EventRecord {
    /// Counts all events of the run from 0, also those that the log has dropped since.
    pub seq: u64,
    /// Microseconds since 1970.
    pub at_micros: u64,
    /// What it happened to: a stage, `run`, `store` or `transport`.
    pub operator_id: &'static str,
    /// What happened.
    pub name: &'static str,
    /// What it concerns.
    pub fields: Vec<(&'static str, Value)>,
}

/// The events of a run in their order. It has a fixed size: when it is full, the oldest event makes room for the next
/// one and is counted as dropped.
#[derive(Debug)]
pub struct EventLog {
    tier: Tier,
    capacity: usize,
    /// One moment on both clocks. Only the first of them never goes back.
    made: (Instant, u64),
    entries: Mutex<Entries>,
}

#[derive(Debug, Default)]
struct Entries {
    kept: VecDeque<EventRecord>,
    recorded: u64,
}

impl EventLog {
    /// A log that takes the events up to `tier` and keeps the last `capacity` of them.
    pub fn new(tier: Tier, capacity: usize) -> Self {
        let since_1970 = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_micros() as u64;
        EventLog { tier, capacity, made: (Instant::now(), since_1970), entries: Mutex::default() }
    }
    /// The tier up to which it takes events.
    pub fn tier(&self) -> Tier {
        self.tier
    }
    /// How many events it keeps.
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    /// Microseconds since 1970.
    pub fn now_micros(&self) -> u64 {
        self.made.1 + self.made.0.elapsed().as_micros() as u64
    }
    /// Records an event, unless it belongs to a higher tier. `fields` is called only if it is recorded.
    pub fn record(
        &self,
        tier: Tier,
        operator_id: &'static str,
        name: &'static str,
        fields: impl FnOnce() -> Vec<(&'static str, Value)>,
    ) {
        if self.tier < tier.max(Tier::Counters) {
            return;
        }
        let fields = fields();
        let mut entries = self.lock();
        let seq = entries.recorded;
        entries.recorded += 1;
        if self.capacity == 0 {
            return;
        }
        if entries.kept.len() == self.capacity {
            entries.kept.pop_front();
        }
        // The time is taken behind the lock, so that it rises with `seq`.
        entries.kept.push_back(EventRecord { seq, at_micros: self.now_micros(), operator_id, name, fields });
    }
    /// The events that are kept, oldest first, and how many were dropped.
    pub fn events(&self) -> (Vec<EventRecord>, u64) {
        let entries = self.lock();
        (entries.kept.iter().cloned().collect(), entries.recorded - entries.kept.len() as u64)
    }
    fn lock(&self) -> MutexGuard<'_, Entries> {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_on_an_edge_falls_into_the_bucket_below() {
        let histogram = Histogram::new(&[1, 2, 4]);
        assert_eq!(histogram.data(), None);
        [0, 1, 2, 3, 4, 5, 100].into_iter().for_each(|value| histogram.observe(value));
        let data = histogram.data().unwrap();
        assert_eq!((&data.buckets[..], data.count, data.sum), (&[2, 1, 2, 2][..], 7, 115));
        assert_eq!((data.min, data.max), (0, 100));
    }

    #[test]
    fn a_gauge_keeps_its_extremes() {
        let gauge = Gauge::default();
        assert_eq!(gauge.data(), None);
        gauge.set(5);
        gauge.add(7);
        gauge.sub(9);
        assert_eq!(gauge.data(), Some(GaugeData { last: 3, min: 3, max: 12 }));
    }

    #[test]
    fn a_full_log_drops_the_oldest_and_counts_them() {
        let log = EventLog::new(Tier::CountersPlusEvents, 2);
        for number in 0..5u64 {
            log.record(Tier::CountersPlusEvents, "run", "tick", || vec![("number", number.into())]);
        }
        log.record(Tier::Full, "run", "tick", || unreachable!("it is above the tier"));
        let (events, dropped) = log.events();
        assert_eq!((events.iter().map(|event| event.seq).collect::<Vec<_>>(), dropped), (vec![3, 4], 3));
        assert!(events[0].at_micros <= events[1].at_micros);
        // Nothing is recorded at the lowest tier, whatever the event asks for.
        let off = EventLog::new(Tier::Off, 2);
        off.record(Tier::Off, "run", "tick", || unreachable!("nothing is recorded"));
        assert_eq!(off.events(), (vec![], 0));
    }
}
