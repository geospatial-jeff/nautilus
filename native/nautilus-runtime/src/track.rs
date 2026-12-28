//! How far the run is: which splits are finished, and which stage has been told of which mark.

use std::collections::BTreeSet;

use nautilus_core::Rank;

/// What a ticket stands for.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Cause {
    /// The split of this rank.
    Split(Rank),
    /// That this stage was told to advance to the mark.
    Advance { stage: usize, mark: Rank },
}

/// A stage to tell, and the mark.
pub(crate) type Wave = (usize, Rank);

/// Changed only when the last ticket of something is gone. All of it is behind one lock; a split is milliseconds of
/// work, so the lock is never busy.
pub(crate) struct Track {
    splits: Rank,
    unfinished: BTreeSet<Rank>,
    closes: BTreeSet<Rank>,
    /// Per stage the last mark it was told, and the last that it and everything it sent because of it is done with.
    told: Vec<Option<Rank>>,
    done: Vec<Option<Rank>>,
}

impl Track {
    pub(crate) fn new(splits: Rank, closes: BTreeSet<Rank>, stages: usize) -> Track {
        Track { splits, unfinished: (0..splits).collect(), closes, told: vec![None; stages], done: vec![None; stages] }
    }

    /// Takes note that the last ticket of `cause` is gone.
    pub(crate) fn finished(&mut self, cause: Cause) {
        match cause {
            Cause::Split(rank) => {
                self.unfinished.remove(&rank);
            }
            Cause::Advance { stage, mark } => self.done[stage] = Some(mark),
        }
    }

    /// The lowest rank that is not finished.
    fn mark(&self) -> Rank {
        self.unfinished.first().copied().unwrap_or(self.splits)
    }

    /// What the splits allow the first stage to be told. Marks at which nothing closes are of no interest, except the
    /// last.
    fn input(&self) -> Option<Rank> {
        match self.mark() {
            end if end == self.splits => Some(end),
            mark => self.closes.range(..=mark).next_back().copied(),
        }
    }

    /// The stages that are to be told now. Each is told one mark at a time, and only what the stage before is done
    /// with, or for the first stage what the splits allow.
    pub(crate) fn waves(&mut self) -> Vec<Wave> {
        let input = self.input();
        let mut waves = vec![];
        for stage in 0..self.told.len() {
            let ready = if stage == 0 { input } else { self.done[stage - 1] };
            if let Some(mark) = ready
                && self.told[stage] == self.done[stage]
                && ready > self.told[stage]
            {
                self.told[stage] = ready;
                waves.push((stage, mark));
            }
        }
        waves
    }

    /// Whether nothing is under way while the split of rank `next` waits to be admitted: those before it are finished,
    /// and every stage is done with what they allow.
    pub(crate) fn is_idle(&self, next: Rank) -> bool {
        self.mark() == next && self.done.iter().all(|done| *done == self.input())
    }

    /// Whether the last stage has been told the last mark, at which the sinks commit.
    pub(crate) fn is_committing(&self) -> bool {
        self.told.last() == Some(&Some(self.splits))
    }

    /// Whether every stage is done with the last mark.
    pub(crate) fn is_over(&self) -> bool {
        self.done.last() == Some(&Some(self.splits))
    }
}
