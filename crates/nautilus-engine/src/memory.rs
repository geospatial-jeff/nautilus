//! What a run needs at least, and the refusal of a limit that is smaller.
//!
//! Only the least can be known: when a split is to be read and everything before it is finished, its bytes and the
//! state that is still open must fit beside what is fixed. With a larger limit more splits are under way at a time.
//!
//! In a run on several processes this is the need of one of them: what its own splits take, and what it holds for
//! the others. Every process checks its own limit.

use nautilus_cache::Kept;
use nautilus_core::physical::PhysicalPlan;
use nautilus_core::{Error, Result};
use nautilus_store::{BYTES_PER_REQUEST, requests};

use crate::REQUESTS;
use crate::deal;
use crate::order::{self, Largest};

/// The room that a process of several keeps for payloads of other processes that have arrived and that no stage has
/// taken in yet. A process whose room is full reads no further payload from its connections, so its senders wait.
/// The room is larger only if one payload can be ([`deal::largest_payload`]).
pub const ROOM_BYTES: u64 = 64 << 20;

/// Bytes, by what needs them.
pub struct Need {
    /// What the process holds now beside its cache: the interpreter, its libraries, rasters, the headers that were
    /// read.
    pub process: u64,
    /// What the decoders and encoders of all instances keep.
    pub buffers: u64,
    /// What `requests` open requests take.
    pub connections: u64,
    pub requests: u64,
    /// What the mergers of this process hold of the groups that it merges for others ([`deal::merger_bytes`]); 0 in
    /// a run on one process.
    pub mergers: u64,
    /// What the cache may keep; 0 in a run on one process. The headers that it gives to others are all given before the
    /// first read, so they need no memory beside this.
    pub cache: u64,
    /// See [`Need::room`].
    room: u64,
    /// The state and the split at the worst moment.
    pub largest: Largest,
    /// The state of each output at that moment, by name.
    state: Vec<(String, u64)>,
}

impl Need {
    /// The need of the process that has this plan: the whole of a run on one process, or one process's part of a
    /// run on several, which has `kept`.
    pub fn of(plan: &PhysicalPlan, kept: Option<&Kept>) -> Result<Need> {
        let sent: usize = plan.splits.iter().map(|split| requests(&split.reads)).sum();
        let requests = REQUESTS.min(sent) as u64;
        let largest = order::largest(&plan.splits, &plan.state);
        let mut state = vec![];
        for output in &plan.outputs {
            let costs = nautilus_operators::state_costs(std::slice::from_ref(output), &plan.splits, plan.instances)?;
            let is_open =
                |cost: &&nautilus_core::physical::StateCost| (cost.opens..cost.closes).contains(&largest.rank);
            state.push((output.name.clone(), costs.iter().filter(is_open).map(|cost| cost.bytes).sum()));
        }
        let payload = if plan.share.is_some() { deal::largest_payload(plan)? } else { 0 };
        let room = if payload > 0 { ROOM_BYTES.max(payload) } else { 0 };
        Ok(Need {
            process: nautilus_runtime::memory::resident_bytes().saturating_sub(kept.map_or(0, Kept::bytes)),
            buffers: plan.fixed_bytes,
            connections: requests * BYTES_PER_REQUEST,
            requests,
            mergers: deal::merger_bytes(plan)?,
            cache: kept.map_or(0, |kept| kept.capacity()),
            room,
            largest,
            state,
        })
    }

    /// What is taken from the limit before the first read.
    pub fn fixed(&self) -> u64 {
        [self.process, self.buffers, self.connections, self.mergers, self.cache, self.room]
            .into_iter()
            .fold(0u64, u64::saturating_add)
    }

    pub fn total(&self) -> u64 {
        self.fixed().saturating_add(self.largest.needed())
    }

    /// The room for payloads of other processes: [`ROOM_BYTES`], or the largest payload if that is more. 0 in a run
    /// on one process.
    pub fn room(&self) -> u64 {
        self.room
    }

    /// The state per output, in brackets.
    pub fn shares(&self) -> String {
        let shares: Vec<_> = self.state.iter().map(|(name, bytes)| format!("{} {}", short(name), mb(*bytes))).collect();
        format!(" ({})", shares.join(", "))
    }

    /// Refuses a limit that is smaller, because the reader would wait for ever.
    pub fn check(&self, limit: u64) -> Result<()> {
        if self.total() <= limit {
            return Ok(());
        }
        // Only a process of several holds memory for other processes.
        let for_others = if self.room == 0 && self.mergers == 0 && self.cache == 0 {
            String::new()
        } else {
            format!(
                " {} for the cache, {} for the groups that this process merges for others and {} for what other \
                 processes send it,",
                mb(self.cache),
                mb(self.mergers),
                mb(self.room)
            )
        };
        Err(Error::memory(format!(
            "the run needs at least {}, and the limit is {}: {} that the process holds already, {} for the buffers of \
             decoders and encoders, {} for {} open requests,{for_others} {} of state open at once{}, and {} for one \
             split",
            mb(self.total()),
            mb(limit),
            mb(self.process),
            mb(self.buffers),
            mb(self.connections),
            self.requests,
            mb(self.largest.state),
            self.shares(),
            mb(self.largest.split),
        )))
    }
}

/// The last part of the path of an output.
pub fn short(name: &str) -> &str {
    name.trim_end_matches('/').rsplit('/').next().unwrap_or(name)
}

/// Bytes for a reader: in MB, with a decimal below 10.
pub fn mb(bytes: u64) -> String {
    let mb = bytes as f64 / 1e6;
    if mb < 10.0 && bytes > 0 { format!("{:.1} MB", mb.max(0.1)) } else { format!("{mb:.0} MB") }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A need of 166 MB without what a process of several holds for the others.
    fn need(mergers: u64, cache: u64, room: u64) -> Need {
        Need {
            process: 100_000_000,
            buffers: 13_000_000,
            connections: 3_000_000,
            requests: 2,
            mergers,
            cache,
            room,
            largest: Largest { rank: 4, state: 20_000_000, split: 30_000_000 },
            state: vec![("out/monthly.zarr".into(), 20_000_000)],
        }
    }

    #[test]
    fn sizes_that_only_a_damaged_file_claims_are_refused() {
        let read = nautilus_core::ReadRange::part("x.tif".into(), 0..1 << 62);
        let split = nautilus_core::Split { item: 0, blocks: vec![0], reads: vec![read; 4], decoded_bytes: 0 };
        let largest = order::largest(&[split], &[]);
        assert_eq!(largest.split, u64::MAX);
        assert!(Need { largest, ..need(0, 0, 0) }.check(1 << 40).is_err());
    }

    #[test]
    fn the_refusal_of_a_run_on_one_process_names_no_other() {
        let need = need(0, 0, 0);
        need.check(166_000_000).unwrap();
        let error = need.check(150_000_000).unwrap_err();
        assert_eq!(error.kind, nautilus_core::ErrorKind::Memory);
        assert_eq!(
            error.message,
            "the run needs at least 166 MB, and the limit is 150 MB: 100 MB that the process holds already, 13 MB for \
             the buffers of decoders and encoders, 3.0 MB for 2 open requests, 20 MB of state open at once \
             (monthly.zarr 20 MB), and 30 MB for one split"
        );
    }

    #[test]
    fn the_refusal_of_a_process_of_several_names_what_it_holds_for_the_others() {
        let need = need(5_000_000, 40_000_000, ROOM_BYTES);
        assert_eq!(need.room(), ROOM_BYTES);
        assert_eq!(need.fixed(), 161_000_000 + ROOM_BYTES);
        need.check(211_000_000 + ROOM_BYTES).unwrap();
        let error = need.check(150_000_000).unwrap_err();
        assert_eq!(error.kind, nautilus_core::ErrorKind::Memory);
        assert_eq!(
            error.message,
            "the run needs at least 278 MB, and the limit is 150 MB: 100 MB that the process holds already, 13 MB for \
             the buffers of decoders and encoders, 3.0 MB for 2 open requests, 40 MB for the cache, 5.0 MB for the \
             groups that this process merges for others and 67 MB for what other processes send it, 20 MB of state open at once \
             (monthly.zarr 20 MB), and 30 MB for one split"
        );
    }

    #[test]
    fn worker_without_peer_payloads_reserves_zero_receive_room() {
        let need = need(0, 40_000_000, 0);
        assert_eq!(need.room(), 0);
        assert_eq!(need.fixed(), 156_000_000);
        let error = need.check(150_000_000).unwrap_err();
        assert!(error.message.contains("40 MB for the cache"), "{}", error.message);
        assert!(error.message.contains("0 MB for what other processes send it"), "{}", error.message);
    }
}
