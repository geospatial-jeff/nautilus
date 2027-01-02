//! Reads the headers of many files with few requests: `async-tiff` parses what is there and says what it lacks.

use std::fmt::Debug;
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, PoisonError};

use async_tiff::error::{AsyncTiffError, AsyncTiffResult};
use async_tiff::metadata::MetadataFetch;
use async_tiff::reader::Endianness;
use bytes::Bytes;
use futures::FutureExt;
use nautilus_core::{Error, Fetch, ReadRange, Result};

/// What is read of every file first. The header of a cloud-optimized GeoTIFF is at the front, and this holds that of an
/// image with 1,000 tiles and its overviews.
pub const FIRST_BYTES: u64 = 16_384;

/// The most that one read of a header asks for. A damaged file can name any number of tiles.
const MOST_BYTES: u64 = 1 << 28;

/// The most tags of a directory. Fewer than 100 are defined.
const MOST_TAGS: u64 = 4096;

/// The parts of one file that have been read.
#[derive(Clone, Debug)]
pub(crate) struct Known(Arc<Mutex<Parts>>);

#[derive(Debug, Default)]
struct Parts {
    /// Where each begins, and its bytes.
    held: Vec<(u64, Bytes)>,
    /// Where the file ends, once a read has met the end.
    end: Option<u64>,
    /// What the parser asked for first of all that is not here.
    lacks: Option<Range<u64>>,
}

impl Known {
    fn with<T>(&self, change: impl FnOnce(&mut Parts) -> T) -> T {
        change(&mut self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

#[async_trait::async_trait]
impl MetadataFetch for Known {
    async fn fetch(&self, range: Range<u64>) -> AsyncTiffResult<Bytes> {
        self.with(|parts| {
            let holds =
                |(first, bytes): &&(u64, Bytes)| *first <= range.start && range.end <= first + bytes.len() as u64;
            if let Some((first, bytes)) = parts.held.iter().find(holds) {
                return Ok(bytes.slice((range.start - first) as usize..(range.end - first) as usize));
            }
            if let Some(end) = parts.end.filter(|end| range.end > *end) {
                return Err(AsyncTiffError::EndOfFile(range.end, end));
            }
            parts.lacks.get_or_insert(range);
            Err(AsyncTiffError::General("more of the file is needed".into()))
        })
    }
}

/// The tags of one directory, and where their values are in the file.
///
/// `async-tiff` makes room for as many tags and values as a directory names before it reads the first of them, and an
/// allocation that fails ends the process. So [`Tags::fetch`] has to find all of them in the file first.
pub(crate) struct Tags {
    values: Vec<(u16, Range<u64>)>,
    order: Endianness,
    /// Where the next directory begins.
    pub next: Option<u64>,
}

impl Tags {
    /// Reads the directory at `at`.
    pub(crate) async fn read(file: &Known, at: u64, is_big: bool, order: Endianness) -> Result<Tags> {
        // Bytes of the number of tags, of a tag, and of a count or an offset.
        let (head, each, wide) = if is_big { (8, 20, 8) } else { (2, 12, 4) };
        let beyond = || Error::data("a directory beyond the end of any file");
        let first = at.checked_add(head).ok_or_else(beyond)?;
        let count = number(&file.fetch(at..first).await.map_err(damaged)?, order);
        if count > MOST_TAGS {
            return Err(Error::data(format!("a directory with {count} tags")));
        }
        let end = first.checked_add(count * each + wide).ok_or_else(beyond)?;
        let bytes = file.fetch(first..end).await.map_err(damaged)?;
        let (tags, next) = bytes.split_at((count * each) as usize);
        let wide = wide as usize;
        let mut values = vec![];
        for (tag, place) in tags.chunks_exact(each as usize).zip((first..).step_by(each as usize)) {
            let (name, kind, count) = (&tag[..2], number(&tag[2..4], order), number(&tag[4..4 + wide], order));
            let size = match kind {
                3 | 8 => 2,
                4 | 9 | 11 | 13 => 4,
                5 | 10 | 12 | 16..=18 => 8,
                _ => 1,
            };
            let is_here = count.checked_mul(size).is_some_and(|bytes| bytes <= wide as u64);
            let start = if is_here { place + 4 + wide as u64 } else { number(&tag[4 + wide..], order) };
            let end = count.checked_mul(size).and_then(|bytes| start.checked_add(bytes)).ok_or_else(beyond)?;
            values.push((number(name, order) as u16, start..end));
        }
        Ok(Tags { values, order, next: Some(number(next, order)).filter(|&next| next != 0) })
    }

    /// Reads the values of all tags.
    pub(crate) async fn fetch(&self, file: &Known) -> Result<()> {
        for (_, range) in &self.values {
            file.fetch(range.clone()).await.map_err(damaged)?;
        }
        Ok(())
    }

    /// The value of a tag that has one whole number.
    pub(crate) async fn number(&self, file: &Known, tag: u16) -> Result<Option<u64>> {
        let Some((_, range)) = self.values.iter().find(|(name, _)| *name == tag) else { return Ok(None) };
        if range.end - range.start > 8 {
            return Err(Error::data(format!("tag {tag} with several values")));
        }
        Ok(Some(number(&file.fetch(range.clone()).await.map_err(damaged)?, self.order)))
    }
}

/// At most eight bytes as a number.
fn number(bytes: &[u8], order: Endianness) -> u64 {
    let add = |number, &byte: &u8| number << 8 | u64::from(byte);
    match order {
        Endianness::BigEndian => bytes.iter().fold(0, add),
        Endianness::LittleEndian => bytes.iter().rev().fold(0, add),
    }
}

/// Calls `parse` for each of `objects` with a reader of its header, and returns what it makes of them. `parse` must
/// await nothing but the reader, and starts again when more of the file has been read. The files are read side by side.
pub(crate) fn read_all<T, P>(fetch: &dyn Fetch, objects: &[Arc<str>], parse: P) -> Result<Vec<T>>
where
    P: AsyncFn(&Arc<str>, &Known) -> Result<T>,
{
    let mut found: Vec<Option<T>> = objects.iter().map(|_| None).collect();
    let known: Vec<_> = objects.iter().map(|_| Known(Arc::default())).collect();
    let mut asks: Vec<(usize, Range<u64>)> = (0..objects.len()).map(|at| (at, 0..FIRST_BYTES)).collect();
    while !asks.is_empty() {
        let reads: Vec<_> =
            asks.iter().map(|(at, range)| ReadRange::part(objects[*at].clone(), range.clone())).collect();
        for ((at, range), bytes) in std::mem::take(&mut asks).into_iter().zip(fetch.read(&reads)?) {
            let known = &known[at];
            known.with(|parts| {
                if (bytes.len() as u64) < range.end - range.start {
                    parts.end = Some(range.start + bytes.len() as u64);
                }
                parts.held.push((range.start, bytes));
            });
            let parsed = guarded(|| {
                let parsed = parse(&objects[at], known).now_or_never();
                parsed.unwrap_or_else(|| Err(Error::internal("the parser of a header waits for something else")))
            });
            // What it lacks comes before what it says: that it lacks something is all that it says then.
            match (known.with(|parts| parts.lacks.take()), parsed) {
                (Some(lacks), _) if lacks.end - lacks.start > MOST_BYTES => {
                    let bytes = lacks.end - lacks.start;
                    return Err(Error::data(format!("{}: a part of its header has {bytes} bytes", objects[at])));
                }
                // Twice as much every time, so that a long header takes few requests.
                (Some(lacks), _) => {
                    let more = known.with(|parts| parts.held.len()) as u32;
                    let end = lacks.end.max(lacks.start.saturating_add(FIRST_BYTES << more.min(8)));
                    asks.push((at, lacks.start..end));
                }
                (None, parsed) => found[at] = Some(parsed.map_err(|e| e.at(&objects[at]))?),
            }
        }
    }
    found.into_iter().map(|image| image.ok_or_else(|| Error::internal("a header was not parsed"))).collect()
}

/// `async-tiff` panics on headers and tiles that are damaged in some ways. This makes an error of it.
pub(crate) fn guarded<T>(work: impl FnOnce() -> Result<T>) -> Result<T> {
    catch_unwind(AssertUnwindSafe(work)).unwrap_or_else(|panic| {
        let text = panic.downcast_ref::<String>().map(String::as_str).or(panic.downcast_ref::<&str>().copied());
        Err(Error::data(format!("not a sound TIFF file: {}", text.unwrap_or("no reason is known"))))
    })
}

/// What `async-tiff` says about a file, as an error of the input.
pub(crate) fn damaged(error: AsyncTiffError) -> Error {
    Error::data(error.to_string())
}
