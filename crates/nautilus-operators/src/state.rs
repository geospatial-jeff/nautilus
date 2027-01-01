//! State and merge stage operators: `Shares`, `FoldKeeper`, `BlockOwner`, and `Merger`.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow::array::ArrayRef;
use arrow::util::display::array_value_to_string;
use nautilus_core::physical::{PhysicalOutput, Place, ReductionSpec, Route};
use nautilus_core::telemetry::{InstanceRecorder, Tier, Value};
use nautilus_core::{Error, Lease, Operator, Out, Payload, Rank, Reduction, Result, State, Strip, To};

use crate::{MERGE, unexpected};

/// A reduction in one place, with its share of what the reader pays for each group.
pub(crate) struct Shares {
    pub(crate) reduction: Box<dyn Reduction>,
    closes: Arc<[Rank]>,
    bytes: u64,
    /// The last mark.
    passed: Rank,
}

impl Shares {
    pub(crate) fn new(output: &PhysicalOutput, place: Place, closes: &Arc<[Rank]>) -> Result<Shares> {
        Ok(Shares {
            reduction: nautilus_reduce::build(&output.reduction, place, closes.clone())?,
            closes: closes.clone(),
            bytes: nautilus_reduce::state_bytes(&output.reduction, place)?,
            passed: 0,
        })
    }

    /// Which groups close at `mark` and have not closed before, also those that got no cell here. Their numbers rise.
    fn closing(&self, mark: Rank) -> impl Iterator<Item = usize> {
        let closing = self.passed + 1..=mark;
        self.closes.iter().enumerate().filter(move |(_, rank)| closing.contains(rank)).map(|(group, _)| group)
    }

    /// Takes out the groups that close, each with its lease, and gives back the shares of those of which nothing is
    /// here. Returns the states, and the numbers of the groups without one.
    pub(crate) fn close(&mut self, mark: Rank, out: &dyn Out) -> Result<(Vec<State>, Vec<u32>)> {
        let closing: Vec<u32> = self.closing(mark).map(|group| group as u32).collect();
        self.passed = mark;
        let mut states = self.reduction.close(mark)?;
        let mut is_here = vec![false; closing.len()];
        for state in &mut states {
            // The reduction gives up everything that closes at or before the mark, so a state of a group that does
            // not close now is one that came after the group had closed.
            let at = closing.binary_search(&state.group);
            is_here[at.map_err(|_| Error::internal("a group got cells after it had closed"))?] = true;
            state.lease = out.lease(self.bytes);
        }
        let absent = closing.into_iter().zip(is_here).filter(|(_, is_here)| !is_here).map(|(group, _)| group);
        let absent: Vec<u32> = absent.collect();
        drop(out.lease(self.bytes * absent.len() as u64));
        Ok((states, absent))
    }
}

/// Shared state-stage mechanics for both [`FoldKeeper`] and [`BlockOwner`]: holds a reduction until its groups close.
pub(crate) struct StateHolder {
    pub(crate) output: usize,
    pub(crate) shares: Shares,
    pub(crate) spec: Arc<ReductionSpec>,
    pub(crate) place: Place,
    /// Per group, where it goes when it closes. `None` in a run on one process, where every group is finished here.
    pub(crate) routes: Option<Arc<[Route]>>,
    /// This process.
    pub(crate) process: usize,
    /// The number of the encode stage.
    pub(crate) encode: usize,
}

impl StateHolder {
    fn route(&self, group: u32) -> Route {
        self.routes.as_ref().map_or(Route::Here, |routes| routes[group as usize])
    }

    /// Sends this process's part of a group to the group's merger: a [`Payload::State`], or a [`Payload::NoState`].
    fn send_part(&self, process: u32, instance: u32, mut part: Payload, out: &dyn Out) -> Result<()> {
        let to = To::Instance { stage: MERGE, instance: instance as usize };
        if process as usize == self.process {
            // With its lease, which the merger drops when it has merged the state.
            return out.send(to, self.output, part);
        }
        // A lease gives its bytes back to the process that made it, so it cannot go with the state.
        let lease = match &mut part {
            Payload::State(state) => std::mem::replace(&mut state.lease, Lease::none()),
            _ => Lease::none(),
        };
        out.send_away(process as usize, to, self.output, part, lease)
    }

    fn record_state(&self, out: &dyn Out) {
        if let Some(recorder) = out.recorder() {
            recorder.holds_state(self.shares.reduction.state_bytes());
        }
    }

    fn advance(&mut self, mark: Rank, out: &dyn Out) -> Result<()> {
        let records = out.recorder().is_some();
        // The groups that are finished here, each with the rows of its result.
        let mut finished = BTreeMap::new();
        let (states, absent) = self.shares.close(mark, out)?;
        let closed = (states.len() + absent.len()) as u64;
        for state in states {
            let group = state.group;
            match self.route(group) {
                Route::Here => {
                    let part = Payload::Result(self.shares.reduction.finish(state)?);
                    if records {
                        finished.insert(group as usize, part.rows());
                    }
                    out.send(To::Any { stage: self.encode }, self.output, part)?;
                }
                Route::Merger { process, instance } => {
                    self.send_part(process, instance, Payload::State(state), out)?;
                }
            }
        }
        for group in absent {
            match self.route(group) {
                Route::Here => {
                    // A group that got no cell has no result, and closes too.
                    if records {
                        finished.insert(group as usize, 0);
                    }
                }
                Route::Merger { process, instance } => {
                    self.send_part(process, instance, Payload::NoState { group }, out)?;
                }
            }
        }
        if let Some(recorder) = out.recorder() {
            // Also the groups whose part went to a merger, which counts each once more when it has all its parts.
            recorder.closed(self.output, closed);
            recorder.holds_state(self.shares.reduction.state_bytes());
            // The event says that a result was made, so for those groups it is the merger's to record.
            for (group, rows) in finished {
                record_closed(recorder, self.output, &self.spec, self.place, group, rows, Some(mark));
            }
        }
        Ok(())
    }
}

/// Records the event `group.closed` for a group whose result has `rows` rows. `mark` is the mark at which it closed;
/// a merger has none, because the last part closes its group and no mark.
fn record_closed(
    recorder: &InstanceRecorder,
    output: usize,
    spec: &ReductionSpec,
    place: Place,
    group: usize,
    rows: u64,
    mark: Option<Rank>,
) {
    recorder.event(Tier::CountersPlusEvents, "group.closed", || {
        let key = |(name, values): &(String, ArrayRef)| {
            let value = array_value_to_string(values, group).unwrap_or_default();
            format!("{name}={value}")
        };
        let keys: Vec<_> = spec.group_keys.iter().map(key).collect();
        let mut fields: Vec<(_, Value)> = vec![
            ("output", output.into()),
            ("group", group.into()),
            ("key", keys.join(", ").into()),
            ("rows", rows.into()),
        ];
        fields.extend(mark.map(|mark| ("split", Value::from(mark))));
        if let Place::Block(block) = place {
            fields.push(("block", (block as u64).into()));
        }
        fields
    });
}

/// Merges partial [`State`] payloads folded by the scan instances (`HeldBy::Scan`).
pub(crate) struct FoldKeeper(pub(crate) StateHolder);

impl Operator for FoldKeeper {
    fn on_data(&mut self, _: usize, payload: Payload, out: &dyn Out) -> Result<()> {
        let Payload::State(state) = payload else { return Err(unexpected("state")) };
        self.0.shares.reduction.merge(state)?;
        self.0.record_state(out);
        Ok(())
    }

    fn on_advance(&mut self, mark: Rank, out: &dyn Out) -> Result<()> {
        self.0.advance(mark, out)
    }
}

/// Owns one spatial block's reduction and folds incoming `Chunk` pieces (`HeldBy::Owners`).
pub(crate) struct BlockOwner(pub(crate) StateHolder);

impl Operator for BlockOwner {
    fn on_data(&mut self, _: usize, payload: Payload, out: &dyn Out) -> Result<()> {
        let Payload::Chunk { chunk, .. } = payload else { return Err(unexpected("state")) };
        for cells in chunk.strips() {
            let columns: Vec<_> = chunk.columns.iter().map(|column| column.slice(cells.clone())).collect();
            let selected = chunk.selected.as_ref().map(|selected| &selected[cells.clone()]);
            self.0.shares.reduction.update(&Strip { chunk: &chunk, cells, selected, columns: &columns })?;
        }
        self.0.record_state(out);
        Ok(())
    }

    fn on_advance(&mut self, mark: Rank, out: &dyn Out) -> Result<()> {
        self.0.advance(mark, out)
    }
}

/// The home of some groups of one output in one place, in a run on several processes: the part of a group that
/// arrives last finishes it.
///
/// It keeps a group after `on_data` has returned and no advance sends the group on, which the first rule of
/// [`nautilus_core::operator`] allows only here. Two things make it safe:
///
/// - The part that arrives last sends the result on in the same call, so the result has the ticket of that part.
/// - At the last mark no part can be on its way any more, so what a group lacks then will never come. Nothing is
///   made of the parts that did.
///
/// The parts give back their leases when they are merged, and a result carries none: what a merger holds is among the
/// fixed bytes of its process.
pub(crate) struct Merger {
    pub(crate) output: usize,
    /// Of the output, for messages.
    pub(crate) name: String,
    pub(crate) reduction: Box<dyn Reduction>,
    pub(crate) spec: Arc<ReductionSpec>,
    pub(crate) place: Place,
    /// Per group, the parts that have not arrived; 0 for a group whose home is not here.
    pub(crate) left: Vec<u32>,
    /// The number of the encode stage.
    pub(crate) encode: usize,
    /// The last mark.
    pub(crate) end: Rank,
}

impl Merger {
    /// What a message calls this instance.
    fn named(&self) -> String {
        match self.place {
            Place::Whole => format!("the merger of {}", self.name),
            Place::Block(block) => format!("the merger of {}, block {block}", self.name),
        }
    }
}

impl Operator for Merger {
    fn on_data(&mut self, _: usize, payload: Payload, out: &dyn Out) -> Result<()> {
        let group = match &payload {
            Payload::State(state) => state.group,
            Payload::NoState { group } => *group,
            _ => return Err(unexpected("merge")),
        };
        // Before the state is merged: one that is not waited for would stay here, where nothing takes it out.
        let Some(left) = self.left.get_mut(group as usize).filter(|left| **left > 0) else {
            let named = self.named();
            return Err(Error::internal(format!("{named} got a part of group {group}, of which it waits for none")));
        };
        *left -= 1;
        let is_last = *left == 0;
        if let Payload::State(state) = payload {
            self.reduction.merge(state)?;
        }
        if is_last {
            let mut rows = 0;
            // Nothing is held if every part was a `NoState`: no process saw a cell, and the group has no result.
            if let Some(state) = self.reduction.take(group) {
                let part = Payload::Result(self.reduction.finish(state)?);
                rows = part.rows();
                out.send(To::Any { stage: self.encode }, self.output, part)?;
            }
            if let Some(recorder) = out.recorder() {
                recorder.closed(self.output, 1);
                record_closed(recorder, self.output, &self.spec, self.place, group as usize, rows, None);
            }
        }
        if let Some(recorder) = out.recorder() {
            recorder.holds_state(self.reduction.state_bytes());
        }
        Ok(())
    }

    fn on_advance(&mut self, mark: Rank, _: &dyn Out) -> Result<()> {
        // The marks before the last are those of this process's own splits and say nothing about the other parts.
        if mark < self.end {
            return Ok(());
        }
        match self.left.iter().enumerate().find(|(_, left)| **left > 0) {
            None => Ok(()),
            Some((group, left)) => Err(Error::internal(format!(
                "{} lacks {left} of the parts of group {group}, and every process has sent its parts",
                self.named()
            ))),
        }
    }
}
