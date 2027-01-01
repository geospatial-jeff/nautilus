//! State that does not fit into memory, in a local file.

use std::env::temp_dir;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use bytes::Bytes;
use nautilus_core::telemetry::StoreRecorder;
use nautilus_core::{Error, Result, Spill};

/// What is put together for one write to the file, because the parts of an object can have a few hundred bytes.
const BUFFER_BYTES: usize = 256 << 10;

/// The store for the state of one process in one run: a folder, or the system's folder for temporary files if `place` is
/// `None`. Nothing is written there before the first state.
///
/// Only local folders can be used yet. Another store needs a second implementation of [`Spill`] and a case here.
pub fn spill(place: Option<&str>, recorder: Option<Arc<StoreRecorder>>) -> Result<Arc<dyn Spill>> {
    if let Some(place) = place {
        if place.contains("://") {
            return Err(Error::unsupported(format!("spill: {place}: only a local folder can be used")));
        }
        if !Path::new(place).is_dir() {
            return Err(Error::invalid(format!("spill: {place} is no folder")));
        }
    }
    let folder = place.map_or_else(temp_dir, PathBuf::from);
    Ok(Arc::new(SpillFile { folder, file: Mutex::default(), end: AtomicU64::new(0), recorder }))
}

/// All objects of a process in one file, which has no name in its folder. So the system frees its space also when the
/// process is killed.
struct SpillFile {
    folder: PathBuf,
    /// Made by the first write.
    file: Mutex<Option<Arc<File>>>,
    /// Where the next object begins. The number of an object is the place of its first byte.
    end: AtomicU64,
    recorder: Option<Arc<StoreRecorder>>,
}

impl std::fmt::Debug for SpillFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SpillFile({})", self.folder.display())
    }
}

/// A file from this place on.
struct From<'a>(&'a File, u64);

impl Write for From<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let written = self.0.write_at(bytes, self.1)?;
        self.1 += written as u64;
        Ok(written)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl SpillFile {
    fn file(&self) -> io::Result<Arc<File>> {
        let mut file = self.file.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(file) = &*file {
            return Ok(file.clone());
        }
        Ok(file.insert(Arc::new(tempfile::tempfile_in(&self.folder)?)).clone())
    }

    fn failed(&self, error: io::Error) -> Error {
        let written = self.end.load(Relaxed);
        Error::io(format!(
            "{}: {error}. State that does not fit into the memory limit is kept there, {written} bytes so far; `spill` \
             names another folder",
            self.folder.display()
        ))
    }
}

impl Spill for SpillFile {
    fn write(&self, parts: Vec<Bytes>) -> Result<u64> {
        let start = Instant::now();
        let bytes = parts.iter().map(|part| part.len() as u64).sum();
        let at = self.end.fetch_add(bytes, Relaxed);
        let written = self.file().and_then(|file| {
            let mut file = BufWriter::with_capacity(BUFFER_BYTES, From(&file, at));
            parts.iter().try_for_each(|part| file.write_all(part))?;
            file.flush()
        });
        written.map_err(|error| self.failed(error))?;
        if let Some(recorder) = &self.recorder {
            recorder.spill_bytes_written.add(bytes);
            recorder.spill_nanos.add(start.elapsed().as_nanos() as u64);
        }
        Ok(at)
    }

    fn read(&self, ranges: &[(u64, Range<u64>)]) -> Result<Vec<Bytes>> {
        let start = Instant::now();
        let file = self.file().map_err(|error| self.failed(error))?;
        let read = ranges.iter().map(|(object, range)| {
            let mut bytes = vec![0; (range.end - range.start) as usize];
            file.read_exact_at(&mut bytes, object + range.start)?;
            Ok(Bytes::from(bytes))
        });
        let read = read.collect::<io::Result<Vec<_>>>().map_err(|error| self.failed(error))?;
        if let Some(recorder) = &self.recorder {
            recorder.spill_bytes_read.add(read.iter().map(|bytes| bytes.len() as u64).sum());
            recorder.spill_nanos.add(start.elapsed().as_nanos() as u64);
        }
        Ok(read)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nautilus_core::ErrorKind;

    #[test]
    fn objects_of_many_threads_come_back_as_they_were_written() {
        let folder = tempfile::tempdir().unwrap();
        let store = spill(folder.path().to_str(), None).unwrap();
        let object = |n: usize| -> Vec<Bytes> {
            (0..50).map(|part| Bytes::from(vec![(n * 7 + part) as u8; part * n * 40])).collect()
        };
        std::thread::scope(|scope| {
            for n in 0..8 {
                let store = &store;
                scope.spawn(move || {
                    let number = store.write(object(n)).unwrap();
                    let whole = object(n).concat();
                    let (half, end) = (whole.len() as u64 / 2, whole.len() as u64);
                    let halves = store.read(&[(number, half..end), (number, 0..half)]).unwrap();
                    assert_eq!([&halves[1][..], &halves[0][..]].concat(), whole);
                });
            }
        });
        assert_eq!(folder.path().read_dir().unwrap().count(), 0, "the file has no name");
    }

    #[test]
    fn a_place_that_cannot_be_used_is_refused_by_name() {
        let refused = |place: &str| spill(Some(place), None).unwrap_err();
        assert_eq!(refused("s3://bucket/spill").kind, ErrorKind::Unsupported);
        assert_eq!(refused("/no/such/folder").kind, ErrorKind::Invalid);
        let folder = tempfile::tempdir().unwrap();
        let store = spill(folder.path().to_str(), None).unwrap();
        folder.close().unwrap();
        let error = store.write(vec![Bytes::from_static(b"state")]).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Io);
        assert!(error.message.contains("`spill` names another folder"), "{error}");
    }
}
