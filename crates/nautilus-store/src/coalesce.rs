//! Range coalescing and streaming demultiplexing for remote requests.

use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use nautilus_core::ReadRange;

use crate::local::is_local;

/// Two ranges of an object with at most this many bytes between them are one request. The tiles of a cloud-optimized
/// GeoTIFF have 8 bytes between them. Whoever joins blocks to a split so that they are one request uses the same number.
pub const JOIN_GAP: u64 = 4096;

/// One request and which of the caller's reads it answers.
pub(crate) struct Joined {
    pub(crate) object: Arc<str>,
    pub(crate) range: Option<Range<u64>>,
    pub(crate) answers: Vec<usize>,
}

/// The reads of one request while its answer arrives.
pub(crate) struct Arriving<'a> {
    reads: &'a [ReadRange],
    /// The reads that are not complete, each with what is there of it.
    pub(crate) open: Vec<(usize, Vec<u8>)>,
    /// Where the next byte of the answer lies in the object.
    pub(crate) at: u64,
}

impl<'a> Arriving<'a> {
    pub(crate) fn new(request: &Joined, reads: &'a [ReadRange]) -> Self {
        let open = request.answers.iter().map(|&read| (read, vec![])).collect();
        Arriving { reads, open, at: request.range.as_ref().map_or(0, |range| range.start) }
    }

    /// Takes the next piece of the answer and calls `take` with each read that it completes.
    /// `answer_end` is the exclusive byte end of the server's actual response, used to bound pre-allocation.
    pub(crate) fn add(&mut self, piece: &Bytes, answer_end: u64, mut take: impl FnMut(usize, Bytes)) {
        let (start, end) = (self.at, self.at + piece.len() as u64);
        self.at = end;
        self.open.retain_mut(|(read, there)| {
            // The end of a whole object is known when nothing more comes.
            let range = self.reads[*read].range.clone().unwrap_or(0..u64::MAX);
            let part = range.start.max(start)..range.end.min(end);
            if part.is_empty() {
                return true;
            }
            let part = (part.start - start) as usize..(part.end - start) as usize;
            if there.is_empty() && part.len() as u64 == range.end - range.start {
                take(*read, piece.slice(part));
                return false;
            }
            if there.is_empty() {
                let capped = range.end.min(answer_end).saturating_sub(range.start);
                there.reserve_exact(self.reads[*read].range.as_ref().map_or(0, |_| capped as usize));
            }
            there.extend_from_slice(&piece[part]);
            let is_complete = range.end <= end;
            if is_complete {
                take(*read, std::mem::take(there).into());
            }
            !is_complete
        });
    }

    /// The object has no more bytes, so what is there of the other reads is all of them.
    pub(crate) fn end(&mut self, mut take: impl FnMut(usize, Bytes)) {
        self.open.drain(..).for_each(|(read, there)| take(read, there.into()));
    }
}

/// How many requests these reads become when they are read together, as those of a split are: 0 for local files.
pub fn requests(reads: &[ReadRange]) -> usize {
    join(reads).iter().filter(|request| !is_local(&request.object)).count()
}

/// Whether a read needs no request, because its range has no bytes.
pub(crate) fn is_empty(read: &ReadRange) -> bool {
    read.range.as_ref().is_some_and(|range| range.is_empty())
}

/// Reads of one object that touch or nearly touch, as one request each.
pub(crate) fn join(reads: &[ReadRange]) -> Vec<Joined> {
    join_with_versions(reads, None)
}

pub(crate) fn join_with_versions(reads: &[ReadRange], versions: Option<&[Option<Arc<str>>]>) -> Vec<Joined> {
    let mut order: Vec<usize> = (0..reads.len()).filter(|&at| !is_empty(&reads[at])).collect();
    order.sort_by_key(|&at| (&reads[at].object, reads[at].range.as_ref().map(|r| r.start)));
    let mut requests: Vec<Joined> = vec![];
    for at in order {
        let read = &reads[at];
        let same_version = |prev: &Joined| match versions {
            Some(versions) => versions[prev.answers[0]] == versions[at],
            None => true,
        };
        if let (Some(last), Some(range)) = (requests.last_mut(), &read.range)
            && last.object == read.object
            && same_version(last)
            && let Some(all) = &mut last.range
            && range.start <= all.end.saturating_add(JOIN_GAP)
        {
            all.end = all.end.max(range.end);
            last.answers.push(at);
        } else {
            requests.push(Joined { object: read.object.clone(), range: read.range.clone(), answers: vec![at] });
        }
    }
    requests
}
