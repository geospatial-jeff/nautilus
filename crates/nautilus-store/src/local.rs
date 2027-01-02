//! Local filesystem reads and directory listings.

use std::fs::{File, Metadata};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;
use std::time::UNIX_EPOCH;

use bytes::Bytes;
use nautilus_core::telemetry::StoreRecorder;
use nautilus_core::{Error, ReadRange, Result};

use crate::{Listed, Loaded};

/// Whether an address names a local file.
pub(crate) fn is_local(object: &str) -> bool {
    !object.contains("://") || object.starts_with("file://")
}

/// Version fingerprint of a local file derived from its size and modification timestamp.
pub(crate) fn local_version(meta: &Metadata) -> Option<Arc<str>> {
    let mtime = meta.modified().ok()?.duration_since(UNIX_EPOCH).ok()?;
    Some(format!("local:{}:{}.{:09}", meta.len(), mtime.as_secs(), mtime.subsec_nanos()).into())
}

/// Reads ranges of local files on the calling thread without version verification.
pub(crate) fn read_local(reads: &[ReadRange], recorder: Option<&StoreRecorder>) -> Result<Vec<Bytes>> {
    let none = vec![None; reads.len()];
    Ok(read_local_checked(reads, &none, recorder)?.into_iter().map(|loaded| loaded.bytes).collect())
}

/// Reads ranges of local files on the calling thread, verifying each file's `(size, mtime)` fingerprint against
/// `versions` when provided so files modified between planning and reading are refused.
pub(crate) fn read_local_checked(
    reads: &[ReadRange],
    versions: &[Option<Arc<str>>],
    recorder: Option<&StoreRecorder>,
) -> Result<Vec<Loaded>> {
    let mut open: Option<(&str, File)> = None;
    let mut answers = Vec::with_capacity(reads.len());
    for (read, expected) in reads.iter().zip(versions) {
        if read.range.as_ref().is_some_and(|r| r.start >= r.end) {
            answers.push(Loaded { bytes: Bytes::new(), version: expected.clone() });
            continue;
        }
        let path = read.object.strip_prefix("file://").unwrap_or(&read.object);
        let failed = |e: std::io::Error| Error::io(format!("{path}: {e}"));
        let file = match &open {
            Some((name, file)) if *name == path => file,
            _ => match File::open(path) {
                Ok(file) => &open.insert((path, file)).1,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound && read.range.is_none() => {
                    if expected.is_some() {
                        return Err(Error::io(format!("{path}: the file was modified while it was read")));
                    }
                    answers.push(Loaded { bytes: Bytes::new(), version: None });
                    continue;
                }
                Err(e) => return Err(failed(e)),
            },
        };
        let meta = file.metadata().map_err(failed)?;
        let found = local_version(&meta);
        if expected.is_some() && found.is_some() && *expected != found {
            return Err(Error::io(format!("{path}: the file was modified while it was read")));
        }
        let size = meta.len();
        let range = read.range.clone().map_or(0..size, |range| range.start.min(size)..range.end.min(size));
        let mut bytes = vec![0; range.end.saturating_sub(range.start) as usize];
        file.read_exact_at(&mut bytes, range.start).map_err(failed)?;
        answers.push(Loaded { bytes: Bytes::from(bytes), version: found });
    }
    if let Some(recorder) = recorder {
        recorder.bytes_read.add(answers.iter().map(|loaded| loaded.bytes.len() as u64).sum());
    }
    Ok(answers)
}

/// Lists local files directly under `address`, or returns `address` itself if it is a file.
pub(crate) fn list_local(address: &str) -> Result<Vec<Listed>> {
    list_local_inner(address, false)
}

/// Lists all local files recursively under `address`, or returns `address` itself if it is a file.
pub(crate) fn list_local_recursive(address: &str) -> Result<Vec<Listed>> {
    list_local_inner(address, true)
}

fn list_local_inner(address: &str, recursive: bool) -> Result<Vec<Listed>> {
    let path = Path::new(address.strip_prefix("file://").unwrap_or(address));
    let failed = |e: std::io::Error| Error::io(format!("{}: {e}", path.display()));
    let about = path.metadata().map_err(failed)?;
    let file = |path: &Path, meta: &Metadata| Listed {
        name: path.display().to_string(),
        size: meta.len(),
        version: local_version(meta),
    };
    if !about.is_dir() {
        return Ok(vec![file(path, &about)]);
    }
    let mut found = vec![];
    walk_local(path, recursive, &mut found)?;
    found.sort();
    Ok(found)
}

fn walk_local(dir: &Path, recursive: bool, found: &mut Vec<Listed>) -> Result<()> {
    let failed = |p: &Path, e: std::io::Error| Error::io(format!("{}: {e}", p.display()));
    for entry in dir.read_dir().map_err(|e| failed(dir, e))? {
        let entry = entry.map_err(|e| failed(dir, e))?.path();
        // Not the entry's own metadata: that of a link is not that of the file.
        let about = entry.metadata().map_err(|e| failed(&entry, e))?;
        if about.is_file() {
            found.push(Listed { name: entry.display().to_string(), size: about.len(), version: local_version(&about) });
        } else if recursive && about.is_dir() {
            walk_local(&entry, true, found)?;
        }
    }
    Ok(())
}

/// Lists names of subdirectories directly under `address`, sorted.
pub(crate) fn folders_local(address: &str) -> Result<Vec<String>> {
    if !is_local(address) {
        return Err(Error::unsupported(format!("{address}: only local directories can be listed")));
    }
    let path = Path::new(address.strip_prefix("file://").unwrap_or(address));
    let failed = |e: std::io::Error| Error::io(format!("{}: {e}", path.display()));
    let mut found = vec![];
    for entry in path.read_dir().map_err(failed)? {
        let entry = entry.map_err(failed)?;
        // Follows links, as `list_local` does.
        if entry.path().is_dir() {
            found.push(entry.file_name().to_string_lossy().into_owned());
        }
    }
    found.sort();
    Ok(found)
}
