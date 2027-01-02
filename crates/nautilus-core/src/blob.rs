//! Native blob-store write contract: immutable objects addressed by URI (`s3://bucket/key`, etc.),
//! with local files as a secondary backend for local targets and tests.
//!
//! No POSIX directory or rename semantics are exposed here:
//!
//! - [`BlobWriter::put`] and [`BlobWriter::put_batch`] write complete objects atomically.
//! - [`BlobWriter::start_upload`] streams a single large object (such as a Parquet file) via
//!   multipart upload on a blob store, becoming visible only when [`BlobUpload::finish`] succeeds.
//! - Multi-object formats such as Zarr commit by writing their root metadata object (`zarr.json`)
//!   last, after all chunk objects are durable.

use std::fmt::Debug;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bytes::Bytes;

use crate::{Error, Result, staged_path};

/// An in-flight streaming upload to one blob URI.
///
/// Nothing becomes visible at the target URI until [`BlobUpload::finish`] succeeds. Dropping an
/// unfinished upload aborts it on a best-effort basis without making partial data visible.
pub trait BlobUpload: Write + Send {
    /// Finalizes the upload and makes the object visible at its target URI. Returns total bytes written.
    fn finish(self: Box<Self>) -> Result<u64>;

    /// Explicitly aborts the upload without publishing the object.
    fn abort(self: Box<Self>);
}

/// Key-value blob-store writer.
///
/// Implementations are blob-store-first (`s3://`, etc.) and may additionally support local paths
/// as a secondary target.
pub trait BlobWriter: Debug + Send + Sync {
    /// Whether `uri` resides in a shared blob store reachable by every process in a cluster
    /// (for example `s3://`), allowing workers to write finished chunks directly without routing
    /// payload bytes through the calling process.
    fn is_shared(&self, uri: &str) -> bool;

    /// Validates that `uri` uses a writable scheme and is syntactically valid.
    fn check_writable(&self, uri: &str) -> Result<()>;

    /// Returns whether an object exists at `uri`.
    fn exists(&self, uri: &str) -> Result<bool>;

    /// Returns whether any object exists under `prefix` (a prefix ending with `/`, or a local directory).
    fn has_prefix(&self, prefix: &str) -> Result<bool>;

    /// Atomically writes `bytes` as the complete object at `uri`.
    fn put(&self, uri: &str, bytes: Bytes) -> Result<()>;

    /// Atomically writes a batch of `(uri, bytes)` objects, concurrently when backed by a remote blob store.
    fn put_batch(&self, objects: Vec<(String, Bytes)>) -> Result<()> {
        for (uri, bytes) in objects {
            self.put(&uri, bytes)?;
        }
        Ok(())
    }

    /// Begins a streaming upload for a single object at `uri`.
    fn start_upload(&self, uri: &str) -> Result<Box<dyn BlobUpload>>;

    /// Deletes the object at `uri` if present. Deleting an absent object succeeds.
    fn delete(&self, uri: &str) -> Result<()>;

    /// Deletes all objects under `prefix` (best-effort cleanup for uncommitted multi-object outputs).
    fn delete_prefix(&self, prefix: &str) -> Result<()>;
}

/// Secondary local-filesystem backend implementing [`BlobWriter`] for local paths and tests.
#[derive(Debug, Default)]
pub struct LocalBlobWriter;

impl LocalBlobWriter {
    /// Returns a shared handle to the local-filesystem blob writer.
    pub fn arc() -> Arc<dyn BlobWriter> {
        Arc::new(LocalBlobWriter)
    }

    /// Resolves a local URI (`file://...` or bare path) into a [`Path`], refusing non-local schemes.
    pub fn local_path(uri: &str) -> Result<&Path> {
        if let Some(rest) = uri.strip_prefix("file://") {
            return Ok(Path::new(rest));
        }
        if uri.contains("://") {
            return Err(Error::unsupported(format!("{uri}: only local files can be written by this writer")));
        }
        Ok(Path::new(uri))
    }
}

impl BlobWriter for LocalBlobWriter {
    fn is_shared(&self, _uri: &str) -> bool {
        false
    }

    fn check_writable(&self, uri: &str) -> Result<()> {
        Self::local_path(uri)?;
        Ok(())
    }

    fn exists(&self, uri: &str) -> Result<bool> {
        Ok(Self::local_path(uri)?.exists())
    }

    fn has_prefix(&self, prefix: &str) -> Result<bool> {
        let path = Self::local_path(prefix.trim_end_matches('/'))?;
        if !path.exists() {
            return Ok(false);
        }
        if path.is_dir() {
            let mut entries = fs::read_dir(path).map_err(|e| Error::io(format!("{}: {e}", path.display())))?;
            return Ok(entries.next().is_some());
        }
        Ok(true)
    }

    fn put(&self, uri: &str, bytes: Bytes) -> Result<()> {
        let path = Self::local_path(uri)?;
        let failed = |e: io::Error| Error::io(format!("{}: {e}", path.display()));
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(failed)?;
        }
        let staged = staged_path(path);
        fs::write(&staged, &bytes).map_err(failed)?;
        fs::rename(&staged, path).map_err(failed)
    }

    fn start_upload(&self, uri: &str) -> Result<Box<dyn BlobUpload>> {
        let target = Self::local_path(uri)?.to_owned();
        let failed = |e: io::Error| Error::io(format!("{}: {e}", target.display()));
        if let Some(parent) = target.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(failed)?;
        }
        let staged = staged_path(&target);
        let file = File::create(&staged).map_err(failed)?;
        Ok(Box::new(LocalUpload { target, staged, writer: Some(BufWriter::new(file)), written: 0 }))
    }

    fn delete(&self, uri: &str) -> Result<()> {
        let path = Self::local_path(uri)?;
        match fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(Error::io(format!("{}: {e}", path.display()))),
        }
    }

    fn delete_prefix(&self, prefix: &str) -> Result<()> {
        let path = Self::local_path(prefix.trim_end_matches('/'))?;
        match fs::remove_dir_all(path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(Error::io(format!("{}: {e}", path.display()))),
        }
    }
}

struct LocalUpload {
    target: PathBuf,
    staged: PathBuf,
    writer: Option<BufWriter<File>>,
    written: u64,
}

impl Write for LocalUpload {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let Some(writer) = &mut self.writer else {
            return Err(io::Error::other("upload already closed"));
        };
        let n = writer.write(buf)?;
        self.written += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        let Some(writer) = &mut self.writer else {
            return Err(io::Error::other("upload already closed"));
        };
        writer.flush()
    }
}

impl BlobUpload for LocalUpload {
    fn finish(mut self: Box<Self>) -> Result<u64> {
        let failed = |e: io::Error| Error::io(format!("{}: {e}", self.target.display()));
        let mut writer = self.writer.take().ok_or_else(|| Error::internal("upload already closed"))?;
        writer.flush().map_err(failed)?;
        drop(writer);
        fs::rename(&self.staged, &self.target).map_err(failed)?;
        Ok(self.written)
    }

    fn abort(mut self: Box<Self>) {
        if self.writer.take().is_some() {
            let _ = fs::remove_file(&self.staged);
        }
    }
}

impl Drop for LocalUpload {
    fn drop(&mut self) {
        if self.writer.take().is_some() {
            let _ = fs::remove_file(&self.staged);
        }
    }
}
