//! How far the run is: which splits are finished, and which stage has been told of which mark.
//!
//! In a run on several processes this also counts what the other processes have said, because two stages wait for
//! them with their last mark ([`Several`]). The marks before the last are told as in a run on one process: they
//! concern only the splits of this one.

use std::collections::BTreeSet;

use nautilus_core::Rank;

/// What a ticket stands for.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Cause {
    /// The split of this rank.
    Split(Rank),
    /// That this stage was told to advance to the mark.
    Advance { stage: usize, mark: Rank },
    /// A payload that another process sent.
    Remote,
}

/// A stage to tell, and the mark.
pub(crate) type Wave = (usize, Rank);

/// What a process of a run on several processes knows of the others, and what it has told them.
///
/// It serves one rule: **a stage is told the last mark only when no payload can reach it any more.** In a run on one
/// process the tickets see to that. Here payloads also come from other processes, whose tickets this one does not
/// hold, so the stages that such payloads can reach wait for what the others say.
pub(crate) struct Several {
    /// The first stage that receives from other processes: the parts of their groups. It is told the last mark when
    /// every other process has said that all its parts are sent. What a process sends lies in the inboxes before what
    /// it says, and an instance with a key handles its inbox in order, so the stage has every part before the mark.
    ///
    /// The stages after it are told the last mark when also nothing of the other processes is under way: what the
    /// parts cause reaches them with the ticket of the part, not with that of an advance.
    gathers: usize,
    /// Whether this process has the sinks. The stages after `gathers` then also receive what the other processes
    /// have encoded, and wait with the last mark until each has said that it is done. A process without sinks never
    /// ends by itself.
    commits: bool,
    others: usize,
    /// Other processes that have said that all their parts are sent.
    closed: usize,
    /// Other processes that have said that they have sent everything.
    done: usize,
    /// Payloads of other processes whose last ticket is not gone.
    under_way: u64,
    said_closed: bool,
    said_done: bool,
}

/// What this process has to tell the others now. Each is true once in a run.
#[derive(Clone, Copy, Default)]
pub(crate) struct Says {
    /// All its parts are sent.
    pub(crate) closed: bool,
    /// Everything is sent, also what the parts of others made it send.
    pub(crate) done: bool,
}

/// Changed only when the last ticket of something is gone, or when another process says something. All of it is
/// behind one lock; a split is milliseconds of work, so the lock is never busy.
pub(crate) struct Track {
    splits: Rank,
    unfinished: BTreeSet<Rank>,
    closes: BTreeSet<Rank>,
    /// Per stage the last mark it was told, and the last that it and everything it sent because of it is done with.
    told: Vec<Option<Rank>>,
    done: Vec<Option<Rank>>,
    several: Option<Several>,
}

impl Track {
    pub(crate) fn new(splits: Rank, closes: BTreeSet<Rank>, stages: usize) -> Track {
        Track {
            splits,
            unfinished: (0..splits).collect(),
            closes,
            told: vec![None; stages],
            done: vec![None; stages],
            several: None,
        }
    }

    /// For a run with `others` other processes. `gathers` must not be the first stage.
    pub(crate) fn with_others(mut self, others: usize, gathers: usize, commits: bool) -> Track {
        self.several = Some(Several {
            gathers,
            commits,
            others,
            closed: 0,
            done: 0,
            under_way: 0,
            said_closed: false,
            said_done: false,
        });
        self
    }

    /// Takes note that the last ticket of `cause` is gone.
    pub(crate) fn finished(&mut self, cause: Cause) {
        match cause {
            Cause::Split(rank) => {
                self.unfinished.remove(&rank);
            }
            Cause::Advance { stage, mark } => self.done[stage] = Some(mark),
            Cause::Remote => {
                if let Some(several) = &mut self.several {
                    several.under_way -= 1;
                }
            }
        }
    }

    /// Takes note that a payload of another process is under way. Its ticket has [`Cause::Remote`].
    pub(crate) fn arrives(&mut self) {
        if let Some(several) = &mut self.several {
            several.under_way += 1;
        }
    }

    /// Takes note that another process has said that all its parts are sent.
    pub(crate) fn peer_closed(&mut self) {
        if let Some(several) = &mut self.several {
            several.closed += 1;
        }
    }

    /// Takes note that another process has said that it has sent everything.
    pub(crate) fn peer_done(&mut self) {
        if let Some(several) = &mut self.several {
            several.done += 1;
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

    /// Whether the other processes allow `stage` to be told `mark`. They hold back only the last mark, see [`Several`].
    fn others_allow(&self, stage: usize, mark: Rank) -> bool {
        let Some(several) = &self.several else { return true };
        if mark < self.splits || stage < several.gathers {
            return true;
        }
        if stage == several.gathers {
            return several.closed == several.others;
        }
        several.under_way == 0 && (!several.commits || several.done == several.others)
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
                && self.others_allow(stage, mark)
            {
                self.told[stage] = ready;
                waves.push((stage, mark));
            }
        }
        waves
    }

    /// What is to be told to the other processes now, which is then taken as told.
    ///
    /// All parts are sent when the stage before the first that receives is done with the last mark: its instances
    /// send the parts while they handle an advance. Everything is sent when the last stage is done with the last
    /// mark, because it was told that mark only when nothing could reach it any more.
    pub(crate) fn says(&mut self) -> Says {
        let end = Some(self.splits);
        let (before, last) = match &self.several {
            Some(several) => (self.done[several.gathers - 1], self.done.last().copied().flatten()),
            None => return Says::default(),
        };
        let Some(several) = &mut self.several else { return Says::default() };
        let closed = !several.said_closed && before == end;
        several.said_closed |= closed;
        let done = !several.commits && !several.said_done && last == end;
        several.said_done |= done;
        Says { closed, done }
    }

    /// Whether this process has told the others that it has sent everything.
    pub(crate) fn has_said_done(&self) -> bool {
        self.several.as_ref().is_some_and(|several| several.said_done)
    }

    /// Whether nothing is under way while the split of rank `next` waits to be admitted: those before it are finished,
    /// and every stage is done with what they allow.
    pub(crate) fn is_idle(&self, next: Rank) -> bool {
        self.mark() == next && self.done.iter().all(|done| *done == self.input())
    }

    /// Whether the last stage has been told the last mark, at which the sinks commit. Never in a process that has no
    /// sinks.
    pub(crate) fn is_committing(&self) -> bool {
        self.several.as_ref().is_none_or(|several| several.commits) && self.told.last() == Some(&Some(self.splits))
    }

    /// Whether every stage is done with the last mark. A process that has no sinks is not over then: it ends when the
    /// one that has them says so.
    pub(crate) fn is_over(&self) -> bool {
        self.several.as_ref().is_none_or(|several| several.commits) && self.done.last() == Some(&Some(self.splits))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lets every stage finish what it was told, and returns what was told on the way.
    fn settle(track: &mut Track) -> Vec<Wave> {
        let mut told = vec![];
        loop {
            let waves = track.waves();
            if waves.is_empty() {
                return told;
            }
            for (stage, mark) in waves {
                track.finished(Cause::Advance { stage, mark });
                told.push((stage, mark));
            }
        }
    }

    #[test]
    fn the_stage_that_receives_parts_waits_with_the_last_mark_for_all_others() {
        // Two splits, a group that closes at rank 1, three stages of which the second receives parts.
        let mut track = Track::new(2, BTreeSet::from([1]), 3).with_others(2, 1, false);
        track.finished(Cause::Split(0));
        assert_eq!(settle(&mut track), [(0, 1), (1, 1), (2, 1)]);
        track.finished(Cause::Split(1));
        assert_eq!(settle(&mut track), [(0, 2)]);
        let says = track.says();
        assert!(says.closed && !says.done);
        track.peer_closed();
        assert_eq!(settle(&mut track), []);
        track.peer_closed();
        assert_eq!(settle(&mut track), [(1, 2), (2, 2)]);
        assert!(!track.is_over(), "a process without sinks ends when it is told to");
    }

    #[test]
    fn a_stage_after_the_parts_waits_until_nothing_of_the_others_is_under_way() {
        let mut track = Track::new(0, BTreeSet::new(), 3).with_others(1, 1, false);
        track.arrives();
        track.peer_closed();
        assert_eq!(settle(&mut track), [(0, 0), (1, 0)], "what the part causes can still reach the last stage");
        let says = track.says();
        assert!(says.closed && !says.done);
        track.finished(Cause::Remote);
        assert_eq!(settle(&mut track), [(2, 0)]);
        let says = track.says();
        assert!(!says.closed && says.done, "each is said once");
        assert!(track.has_said_done());
        assert!(!track.says().done);
    }

    #[test]
    fn where_the_sinks_are_the_last_mark_waits_until_every_other_process_is_done() {
        let mut track = Track::new(1, BTreeSet::new(), 4).with_others(1, 1, true);
        track.finished(Cause::Split(0));
        track.peer_closed();
        assert_eq!(settle(&mut track), [(0, 1), (1, 1)]);
        track.arrives();
        track.peer_done();
        assert_eq!(settle(&mut track), [], "a payload of the other process is still under way");
        assert!(!track.is_committing());
        track.finished(Cause::Remote);
        assert_eq!(track.waves(), [(2, 1)]);
        track.finished(Cause::Advance { stage: 2, mark: 1 });
        assert_eq!(track.waves(), [(3, 1)]);
        assert!(track.is_committing() && !track.is_over());
        track.finished(Cause::Advance { stage: 3, mark: 1 });
        assert!(track.is_over());
        assert!(!track.says().done, "the process with the sinks tells nobody that it is done");
    }
}
