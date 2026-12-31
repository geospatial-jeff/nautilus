//! What a run counts and records about itself.
//!
//! The calls on the way of the data only add to raw numbers. Nothing here divides, sums up or judges: that is the
//! work of whoever reads a snapshot, and `nautilus.telemetry` in Python does it. `DESIGN.md` says why.
//!
//! - `model.rs` has the instruments (counter, gauge, histogram, log of events) and the plain values that a reader gets.
//! - `recorder.rs` says which instruments an instance, the run, the store and the connections to other processes have,
//!   and under which name each is read.
//!
//! `nautilus_runtime::RecorderRegistry` holds the recorders of a run and reads them.
//!
//! What must hold here:
//!
//! - **A recorder has one writer and no lock.** An [`InstanceRecorder`] is written by the thread that has the instance,
//!   and an instance is on one thread at a time. So its counters lie in cache lines that no other thread writes. What
//!   several threads write, the figures of the run, of the store and of the traffic between processes, changes once
//!   per split, frame or request and not per cell. All instruments are atomic numbers, so those writers do not wait
//!   for each other either.
//! - **Reading stops nobody.** A reader loads the numbers while they are written. Each is right by itself, but two of
//!   one snapshot can be a frame apart. When the run is over its threads have ended, and all numbers belong together.
//! - **What is not switched on costs nothing.** At [`Tier::Off`] there is no recorder: every place that would write
//!   to one finds `None`, and then looks at no clock and at no mask. An event above the tier is not put together.
//! - **An instrument is a field, not a name.** Writing to it looks nothing up, and a name that nobody declared cannot
//!   be written. The names exist only in the functions that read.
//!
//! The one lock is that of the [`EventLog`]. Events are rare: one per group, output, wait or repeated request.

mod model;
mod recorder;

pub use model::{
    Counter, DURATION_US_BUCKETS, EventLog, EventRecord, Gauge, GaugeData, Histogram, HistogramData, InstanceSnapshot,
    Labels, ROWS_BUCKETS, Value,
};
pub use recorder::{
    InstanceRecorder, Origin, OutputRecorder, PeerRecorder, RunRecorder, StageRecorder, StoreRecorder, Timer,
    TransportRecorder,
};

/// How much a run records. Names and numbers are those of `nautilus.telemetry.Tier`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Tier {
    /// Nothing.
    Off = 0,
    /// All counters, gauges and histograms, and the events that a run has once: planned, each output committed,
    /// cancelled, failed, and in a run on several processes connected, ready and closed.
    #[default]
    Counters = 1,
    /// Also an event per closed group, per repeated request and per wait for memory.
    CountersPlusEvents = 2,
    /// Also an event per finished split, and the bytes of everything that passes between the stages.
    Full = 3,
}

impl Tier {
    /// The tier with this number.
    pub fn from_number(number: u8) -> Option<Tier> {
        [Tier::Off, Tier::Counters, Tier::CountersPlusEvents, Tier::Full].into_iter().find(|tier| *tier as u8 == number)
    }
}
