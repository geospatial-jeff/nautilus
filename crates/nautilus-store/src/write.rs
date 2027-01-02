//! Native S3 blob-store writes (single-PUT, concurrent batches, and streaming multipart upload),
//! with local files delegated as a secondary backend.

use std::fmt;
use std::io::{self, Write};
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::Ordering::SeqCst;
use std::time::Duration;

use bytes::Bytes;
use futures::future::try_join_all;
use futures::stream::{self, StreamExt};
use nautilus_core::{BlobUpload, BlobWriter, Error, LocalBlobWriter, Result};
use object_store::aws::AmazonS3;
use object_store::list::{PaginatedListOptions, PaginatedListResult};
use object_store::path::Path as Key;
use object_store::{MultipartUpload, ObjectStore, ObjectStoreExt, PutPayload};
use tokio::runtime::Handle;
use tokio::time::timeout;

use crate::client::{in_bucket, is_s3};
use crate::local;
use crate::remote::{Failure, Remote, unless};

/// Fixed multipart part size: 8 MiB (above the 5 MiB S3/R2/GCS minimum, fixed for all non-final parts).
const PART_SIZE: usize = 8 * 1024 * 1024;

/// Maximum multipart parts uploaded concurrently per streaming upload (~32 MiB buffered).
const MAX_IN_FLIGHT_PARTS: usize = 4;

/// Minimum per-request patience for large body uploads (single PUT or 8 MiB multipart part).
const UPLOAD_PATIENCE_FLOOR: Duration = Duration::from_secs(60);

/// Best-effort timeout for aborting an unfinished multipart upload.
const ABORT_TIMEOUT: Duration = Duration::from_secs(10);

/// Blob-store writer backed by a [`Store`](crate::Store)'s remote S3 client pool,
/// with local paths delegated to [`LocalBlobWriter`].
pub(crate) struct StoreWriter(Arc<Remote>);

impl StoreWriter {
    pub(crate) fn new(remote: Arc<Remote>) -> Self {
        StoreWriter(remote)
    }
}

impl fmt::Debug for StoreWriter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("StoreWriter")
    }
}

fn s3_key(uri: &str) -> Result<(&str, Key)> {
    let (bucket, key) = in_bucket(uri)?;
    if key.as_ref().is_empty() {
        return Err(Error::invalid(format!("{uri}: an s3 target must name an object or prefix")));
    }
    Ok((bucket, key))
}

fn unsupported_write(uri: &str) -> Error {
    Error::unsupported(format!("{uri}: only s3:// and local files can be written"))
}

impl BlobWriter for StoreWriter {
    fn is_shared(&self, uri: &str) -> bool {
        is_s3(uri)
    }

    fn check_writable(&self, uri: &str) -> Result<()> {
        if is_s3(uri) {
            s3_key(uri)?;
            return Ok(());
        }
        if local::is_local(uri) {
            return LocalBlobWriter.check_writable(uri);
        }
        Err(unsupported_write(uri))
    }

    fn exists(&self, uri: &str) -> Result<bool> {
        if is_s3(uri) {
            return self.0.to_wait()?.io()?.block_on(self.0.exists_s3(uri));
        }
        if local::is_local(uri) {
            return LocalBlobWriter.exists(uri);
        }
        Err(unsupported_write(uri))
    }

    fn has_prefix(&self, prefix: &str) -> Result<bool> {
        if is_s3(prefix) {
            return self.0.to_wait()?.io()?.block_on(self.0.has_prefix_s3(prefix));
        }
        if local::is_local(prefix) {
            return LocalBlobWriter.has_prefix(prefix);
        }
        Err(unsupported_write(prefix))
    }

    fn put(&self, uri: &str, bytes: Bytes) -> Result<()> {
        if is_s3(uri) {
            return self.0.to_wait()?.io()?.block_on(self.0.put_s3(uri, bytes));
        }
        if local::is_local(uri) {
            return LocalBlobWriter.put(uri, bytes);
        }
        Err(unsupported_write(uri))
    }

    fn put_batch(&self, objects: Vec<(String, Bytes)>) -> Result<()> {
        if objects.is_empty() {
            return Ok(());
        }
        if objects.iter().all(|(uri, _)| is_s3(uri)) {
            return self.0.to_wait()?.io()?.block_on(self.0.put_batch_s3(objects));
        }
        for (uri, bytes) in objects {
            self.put(&uri, bytes)?;
        }
        Ok(())
    }

    fn start_upload(&self, uri: &str) -> Result<Box<dyn BlobUpload>> {
        if is_s3(uri) {
            let (bucket, key) = s3_key(uri)?;
            // Validate runtime context and bucket configuration upfront at open().
            let _ = self.0.to_wait()?;
            let client = self.0.bucket(bucket)?;
            return Ok(Box::new(S3Upload::new(self.0.clone(), uri.to_string(), client, key)));
        }
        if local::is_local(uri) {
            return LocalBlobWriter.start_upload(uri);
        }
        Err(unsupported_write(uri))
    }

    fn delete(&self, uri: &str) -> Result<()> {
        if is_s3(uri) {
            return self.0.to_wait()?.io()?.block_on(self.0.delete_s3(uri));
        }
        if local::is_local(uri) {
            return LocalBlobWriter.delete(uri);
        }
        Err(unsupported_write(uri))
    }

    fn delete_prefix(&self, prefix: &str) -> Result<()> {
        if is_s3(prefix) {
            return self.0.to_wait()?.io()?.block_on(self.0.delete_prefix_s3(prefix));
        }
        if local::is_local(prefix) {
            return LocalBlobWriter.delete_prefix(prefix);
        }
        Err(unsupported_write(prefix))
    }
}

impl Remote {
    /// Runs `work` until it finishes or the store is stopped.
    async fn with_stop<T>(&self, work: impl Future<Output = Result<T>>) -> Result<T> {
        let mut stop = pin!(self.stop.notified());
        stop.as_mut().enable();
        if self.is_stopped.load(SeqCst) {
            return Err(Error::cancelled("stopped"));
        }
        unless(stop, work).await.unwrap_or_else(|| Err(Error::cancelled("stopped")))
    }

    fn upload_patience(&self) -> Duration {
        self.patience.max(UPLOAD_PATIENCE_FLOOR)
    }

    async fn exists_s3(&self, uri: &str) -> Result<bool> {
        let (bucket, key) = s3_key(uri)?;
        let client = self.bucket(bucket)?;
        self.with_stop(async { Ok(self.answered(uri, || self.about(&*client, &key)).await?.is_some()) }).await
    }

    async fn has_prefix_s3(&self, prefix: &str) -> Result<bool> {
        let (bucket, key) = s3_key(prefix)?;
        let client = self.bucket(bucket)?;
        let key_prefix = format!("{key}/");
        self.with_stop(async {
            let page = || {
                let options = PaginatedListOptions { max_keys: Some(1), ..Default::default() };
                self.page(&client, Some(key_prefix.as_str()), options)
            };
            let PaginatedListResult { result, .. } = self.answered(prefix, page).await?;
            Ok(!result.objects.is_empty())
        })
        .await
    }

    async fn put_s3(&self, uri: &str, bytes: Bytes) -> Result<()> {
        let (bucket, key) = s3_key(uri)?;
        let client = self.bucket(bucket)?;
        self.with_stop(self.put_one(&client, uri, &key, bytes)).await
    }

    async fn put_batch_s3(&self, objects: Vec<(String, Bytes)>) -> Result<()> {
        let mut resolved = Vec::with_capacity(objects.len());
        for (uri, bytes) in objects {
            let (bucket, key) = s3_key(&uri)?;
            let client = self.bucket(bucket)?;
            resolved.push((client, uri, key, bytes));
        }
        let uploads = resolved.iter().map(|(client, uri, key, bytes)| self.put_one(client, uri, key, bytes.clone()));
        self.with_stop(try_join_all(uploads)).await.map(drop)
    }

    async fn put_one(&self, client: &AmazonS3, uri: &str, key: &Key, bytes: Bytes) -> Result<()> {
        let wait = self.upload_patience();
        self.answered(uri, || {
            let payload = PutPayload::from_bytes(bytes.clone());
            async move {
                let stalled = |_| self.stalled(true);
                timeout(wait, client.put(key, payload))
                    .await
                    .map_err(stalled)?
                    .map_err(|error| Failure::of(&error, true))?;
                Ok(())
            }
        })
        .await
    }

    async fn delete_s3(&self, uri: &str) -> Result<()> {
        let (bucket, key) = s3_key(uri)?;
        let client = self.bucket(bucket)?;
        self.with_stop(self.answered(uri, || async {
            let stalled = |_| self.stalled(true);
            match timeout(self.patience, client.delete(&key)).await.map_err(stalled)? {
                Ok(()) | Err(object_store::Error::NotFound { .. }) => Ok(()),
                Err(error) => Err(Failure::of(&error, true)),
            }
        }))
        .await
    }

    async fn delete_prefix_s3(&self, prefix: &str) -> Result<()> {
        let (bucket, key) = s3_key(prefix)?;
        let client = self.bucket(bucket)?;
        let key_prefix = format!("{key}/");
        self.with_stop(async {
            let mut keys = Vec::new();
            let mut token = None;
            loop {
                let page = || {
                    let options = PaginatedListOptions { page_token: token.clone(), ..Default::default() };
                    self.page(&client, Some(key_prefix.as_str()), options)
                };
                let PaginatedListResult { result, page_token } = self.answered(prefix, page).await?;
                keys.extend(result.objects.into_iter().map(|object| object.location));
                token = page_token;
                if token.is_none() {
                    break;
                }
            }
            if keys.is_empty() {
                return Ok(());
            }
            let wait = self.upload_patience();
            let _slot = self.slots.acquire().await.map_err(|_| Error::internal("the store is closed"))?;
            let mut results = client.delete_stream(stream::iter(keys.into_iter().map(Ok)).boxed());
            while let Some(item) = timeout(wait, results.next())
                .await
                .map_err(|_| Error::io(format!("{prefix}: {}", self.stalled(true).message)))?
            {
                match item {
                    Ok(_) | Err(object_store::Error::NotFound { .. }) => {}
                    Err(error) => return Err(Error::io(format!("{prefix}: {}", Failure::of(&error, true).message))),
                }
            }
            Ok(())
        })
        .await
    }
}

/// Streaming upload to one S3 object.
///
/// Objects smaller than [`PART_SIZE`] (8 MiB) are uploaded in a single atomic `PutObject` on
/// [`BlobUpload::finish`]. Larger objects stream fixed 8 MiB multipart parts concurrently (up to
/// [`MAX_IN_FLIGHT_PARTS`] at a time) and publish atomically on `CompleteMultipartUpload`.
struct S3Upload {
    remote: Arc<Remote>,
    uri: String,
    client: Arc<AmazonS3>,
    key: Key,
    buf: Vec<u8>,
    pending: Vec<Bytes>,
    upload: Option<Box<dyn MultipartUpload>>,
    written: u64,
    finished: bool,
}

impl S3Upload {
    fn new(remote: Arc<Remote>, uri: String, client: Arc<AmazonS3>, key: Key) -> Self {
        S3Upload {
            remote,
            uri,
            client,
            key,
            buf: Vec::new(),
            pending: Vec::new(),
            upload: None,
            written: 0,
            finished: false,
        }
    }

    /// Uploads all queued `pending` parts concurrently as part of the multipart upload.
    fn flush_pending(&mut self) -> Result<()> {
        let parts = std::mem::take(&mut self.pending);
        if parts.is_empty() {
            return Ok(());
        }
        let io = self.remote.to_wait()?.io()?;
        let wait = self.remote.upload_patience();
        io.block_on(self.remote.with_stop(async {
            if self.upload.is_none() {
                let started = self
                    .remote
                    .answered(&self.uri, || async {
                        let stalled = |_| self.remote.stalled(true);
                        timeout(self.remote.patience, self.client.put_multipart(&self.key))
                            .await
                            .map_err(stalled)?
                            .map_err(|error| Failure::of(&error, true))
                    })
                    .await?;
                self.upload = Some(started);
            }
            let upload = self.upload.as_mut().ok_or_else(|| Error::internal("multipart upload missing"))?;
            let futures: Vec<_> = parts
                .into_iter()
                .map(|chunk| {
                    let part = upload.put_part(PutPayload::from_bytes(chunk));
                    let remote = &self.remote;
                    let uri = &self.uri;
                    async move {
                        let _slot = remote.slots.acquire().await.map_err(|_| Error::internal("the store is closed"))?;
                        let attempt = async {
                            let stalled = |_| remote.stalled(true);
                            timeout(wait, part).await.map_err(stalled)?.map_err(|error| Failure::of(&error, true))
                        };
                        remote.sent(attempt).await.map_err(|failure| Error::io(format!("{uri}: {}", failure.message)))
                    }
                })
                .collect();
            try_join_all(futures).await.map(drop)
        }))
    }

    fn abort_if_open(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        let Some(mut upload) = self.upload.take() else { return };
        if let Ok(handle) = Handle::try_current() {
            handle.spawn(async move {
                let _ = timeout(ABORT_TIMEOUT, upload.abort()).await;
            });
            return;
        }
        if let Ok(shared) = self.remote.to_wait()
            && let Ok(io) = shared.io()
        {
            let _ = io.block_on(timeout(ABORT_TIMEOUT, upload.abort()));
        }
    }
}

impl Write for S3Upload {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.finished {
            return Err(io::Error::other("upload already closed"));
        }
        self.buf.extend_from_slice(data);
        self.written += data.len() as u64;
        while self.buf.len() >= PART_SIZE {
            let tail = self.buf.split_off(PART_SIZE);
            let chunk = std::mem::replace(&mut self.buf, tail);
            self.pending.push(Bytes::from(chunk));
            if self.pending.len() >= MAX_IN_FLIGHT_PARTS {
                self.flush_pending().map_err(|e| io::Error::other(e.to_string()))?;
            }
        }
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.finished {
            return Err(io::Error::other("upload already closed"));
        }
        Ok(())
    }
}

impl BlobUpload for S3Upload {
    fn finish(mut self: Box<Self>) -> Result<u64> {
        if self.finished {
            return Err(Error::internal("upload already closed"));
        }
        // Single-PUT fast path for objects smaller than PART_SIZE.
        if self.upload.is_none() && self.pending.is_empty() {
            let bytes = Bytes::from(std::mem::take(&mut self.buf));
            self.finished = true;
            self.remote.to_wait()?.io()?.block_on(self.remote.put_s3(&self.uri, bytes))?;
            return Ok(self.written);
        }
        if !self.buf.is_empty() {
            let tail = std::mem::take(&mut self.buf);
            self.pending.push(Bytes::from(tail));
        }
        self.flush_pending()?;
        let mut upload = self.upload.take().ok_or_else(|| Error::internal("multipart upload missing"))?;
        self.finished = true;
        let wait = self.remote.upload_patience();
        let uri = &self.uri;
        self.remote.to_wait()?.io()?.block_on(self.remote.with_stop(async {
            let _slot = self.remote.slots.acquire().await.map_err(|_| Error::internal("the store is closed"))?;
            let attempt = async {
                let stalled = |_| self.remote.stalled(true);
                timeout(wait, upload.complete()).await.map_err(stalled)?.map_err(|error| Failure::of(&error, true))
            };
            self.remote.sent(attempt).await.map_err(|failure| Error::io(format!("{uri}: {}", failure.message)))?;
            Ok(())
        }))?;
        Ok(self.written)
    }

    fn abort(mut self: Box<Self>) {
        self.abort_if_open();
    }
}

impl Drop for S3Upload {
    fn drop(&mut self) {
        self.abort_if_open();
    }
}
