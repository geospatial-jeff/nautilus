//! What a run needs at least, and the refusal of a limit that is smaller.
//!
//! Only the least can be known: when a split is to be read and everything before it is finished, its bytes and the
//! state that is still open must fit beside what is fixed. With a larger limit more splits are under way at a time.

use nautilus_core::physical::PhysicalPlan;
use nautilus_core::{Error, Result};
use nautilus_store::{BYTES_PER_REQUEST, requests};

use crate::REQUESTS;
use crate::order::{self, Largest};

/// Bytes, by what needs them.
pub struct Need {
    /// What the process holds now: the interpreter, its libraries, rasters, the headers that were read.
    pub process: u64,
    /// What the decoders and encoders of all instances keep.
    pub buffers: u64,
    /// What `requests` open requests take.
    pub connections: u64,
    pub requests: u64,
    /// The state and the split at the worst moment.
    pub largest: Largest,
    /// The state of each output at that moment, by name.
    state: Vec<(String, u64)>,
}

impl Need {
    pub fn of(plan: &PhysicalPlan) -> Result<Need> {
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
        Ok(Need {
            process: nautilus_runtime::memory::resident_bytes(),
            buffers: plan.fixed_bytes,
            connections: requests * BYTES_PER_REQUEST,
            requests,
            largest,
            state,
        })
    }

    /// What is taken from the limit before the first read.
    pub fn fixed(&self) -> u64 {
        self.process + self.buffers + self.connections
    }

    pub fn total(&self) -> u64 {
        self.fixed() + self.largest.needed()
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
        Err(Error::memory(format!(
            "the run needs at least {}, and the limit is {}: {} that the process holds already, {} for the buffers of \
             decoders and encoders, {} for {} open requests, {} of state open at once{}, and {} for one split",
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
