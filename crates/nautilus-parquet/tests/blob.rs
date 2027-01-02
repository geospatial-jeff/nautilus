//! Blob-store-first Parquet writing tests using an in-memory shared blob store.

#[path = "../../nautilus-zarr/tests/common/mod.rs"]
mod common;

use std::collections::BTreeMap;
use std::io::{self, Write};
use std::sync::{Arc, Mutex};

use arrow::array::{ArrayRef, Float64Array, Int64Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema};
use bytes::Bytes;
use common::read_all;
use nautilus_core::{
    BlobUpload, BlobWriter, Encoded, Error, ErrorKind, Fetch, Lease, ReadRange, Result, ResultData, ResultPart, Sink,
    Source, Values,
};
use nautilus_parquet::{FileWriter, Files};

#[derive(Debug, Default)]
struct MemoryBlobStore {
    objects: Mutex<BTreeMap<String, Bytes>>,
    aborted: Mutex<usize>,
}

impl MemoryBlobStore {
    fn arc() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn keys(&self) -> Vec<String> {
        self.objects.lock().unwrap().keys().cloned().collect()
    }

    fn get(&self, uri: &str) -> Option<Bytes> {
        self.objects.lock().unwrap().get(uri).cloned()
    }

    fn aborted(&self) -> usize {
        *self.aborted.lock().unwrap()
    }
}

struct MemoryUpload {
    store: Arc<MemoryBlobStore>,
    uri: String,
    buf: Vec<u8>,
    finished: bool,
}

impl Write for MemoryUpload {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl BlobUpload for MemoryUpload {
    fn finish(mut self: Box<Self>) -> Result<u64> {
        let len = self.buf.len() as u64;
        self.finished = true;
        self.store.objects.lock().unwrap().insert(self.uri.clone(), Bytes::from(std::mem::take(&mut self.buf)));
        Ok(len)
    }

    fn abort(mut self: Box<Self>) {
        if !self.finished {
            self.finished = true;
            *self.store.aborted.lock().unwrap() += 1;
        }
    }
}

impl Drop for MemoryUpload {
    fn drop(&mut self) {
        if !self.finished {
            self.finished = true;
            *self.store.aborted.lock().unwrap() += 1;
        }
    }
}

impl BlobWriter for MemoryBlobStore {
    fn is_shared(&self, uri: &str) -> bool {
        uri.starts_with("s3://")
    }

    fn check_writable(&self, uri: &str) -> Result<()> {
        if uri.starts_with("s3://") {
            Ok(())
        } else {
            Err(Error::unsupported(format!("{uri}: only s3:// can be written")))
        }
    }

    fn exists(&self, uri: &str) -> Result<bool> {
        Ok(self.objects.lock().unwrap().contains_key(uri))
    }

    fn has_prefix(&self, prefix: &str) -> Result<bool> {
        Ok(self.objects.lock().unwrap().keys().any(|key| key.starts_with(prefix)))
    }

    fn put(&self, uri: &str, bytes: Bytes) -> Result<()> {
        self.objects.lock().unwrap().insert(uri.to_string(), bytes);
        Ok(())
    }

    fn start_upload(&self, _uri: &str) -> Result<Box<dyn BlobUpload>> {
        Err(Error::internal("use Arc<MemoryBlobStore>"))
    }

    fn delete(&self, uri: &str) -> Result<()> {
        self.objects.lock().unwrap().remove(uri);
        Ok(())
    }

    fn delete_prefix(&self, prefix: &str) -> Result<()> {
        self.objects.lock().unwrap().retain(|key, _| !key.starts_with(prefix));
        Ok(())
    }
}

#[derive(Debug)]
struct SharedMemory(Arc<MemoryBlobStore>);

impl BlobWriter for SharedMemory {
    fn is_shared(&self, uri: &str) -> bool {
        self.0.is_shared(uri)
    }

    fn check_writable(&self, uri: &str) -> Result<()> {
        self.0.check_writable(uri)
    }

    fn exists(&self, uri: &str) -> Result<bool> {
        self.0.exists(uri)
    }

    fn has_prefix(&self, prefix: &str) -> Result<bool> {
        self.0.has_prefix(prefix)
    }

    fn put(&self, uri: &str, bytes: Bytes) -> Result<()> {
        self.0.put(uri, bytes)
    }

    fn start_upload(&self, uri: &str) -> Result<Box<dyn BlobUpload>> {
        Ok(Box::new(MemoryUpload { store: self.0.clone(), uri: uri.to_string(), buf: Vec::new(), finished: false }))
    }

    fn delete(&self, uri: &str) -> Result<()> {
        self.0.delete(uri)
    }

    fn delete_prefix(&self, prefix: &str) -> Result<()> {
        self.0.delete_prefix(prefix)
    }
}

impl Fetch for MemoryBlobStore {
    fn read(&self, reads: &[ReadRange]) -> Result<Vec<Bytes>> {
        let objects = self.objects.lock().unwrap();
        let mut out = Vec::with_capacity(reads.len());
        for read in reads {
            let Some(bytes) = objects.get(read.object.as_ref()) else {
                if read.range.is_none() {
                    out.push(Bytes::new());
                    continue;
                }
                return Err(Error::io(format!("{}: not found", read.object)));
            };
            let slice = match &read.range {
                Some(range) => bytes.slice(range.start as usize..range.end.min(bytes.len() as u64) as usize),
                None => bytes.clone(),
            };
            out.push(slice);
        }
        Ok(out)
    }

    fn list(&self, address: &str) -> Result<Vec<(String, u64)>> {
        let objects = self.objects.lock().unwrap();
        if let Some(bytes) = objects.get(address) {
            return Ok(vec![(address.to_string(), bytes.len() as u64)]);
        }
        let prefix = format!("{}/", address.trim_end_matches('/'));
        Ok(objects.iter().filter(|(k, _)| k.starts_with(&prefix)).map(|(k, v)| (k.clone(), v.len() as u64)).collect())
    }

    fn folders(&self, address: &str) -> Result<Vec<String>> {
        Err(Error::unsupported(format!("{address}: blob store has no folders")))
    }

    fn writer(&self) -> Arc<dyn BlobWriter> {
        Arc::new(SharedMemory(Arc::new(MemoryBlobStore::default())))
    }
}

#[test]
fn writes_parquet_directly_to_blob_store_and_reads_back() {
    let store = MemoryBlobStore::arc();
    let writer_handle: Arc<dyn BlobWriter> = Arc::new(SharedMemory(store.clone()));
    let target = "s3://bucket/results/summary.parquet";

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("score", DataType::Float64, true),
    ]));
    let mut writer = FileWriter::new(target, writer_handle.clone());
    writer.open().unwrap();
    let mut encoder = writer.encoder().unwrap();

    for batch_idx in 0..3i64 {
        let start = batch_idx * 500;
        let ids: ArrayRef = Arc::new(Int64Array::from_iter_values(start..start + 500));
        let scores: ArrayRef =
            Arc::new(Float64Array::from_iter((start..start + 500).map(|i| (i % 4 != 0).then_some(i as f64 * 0.5))));
        let batch = RecordBatch::try_new(schema.clone(), vec![ids, scores]).unwrap();
        let encoded = encoder.encode(ResultPart { data: ResultData::Table(batch), lease: Lease::none() }).unwrap();
        writer.add(encoded).unwrap();
    }

    // Nothing is visible in the blob store before commit().
    assert!(store.keys().is_empty(), "visible before commit: {:?}", store.keys());

    writer.commit().unwrap();
    assert_eq!(store.keys(), vec![target.to_string()]);
    assert_eq!(writer.bytes_written(), store.get(target).unwrap().len() as u64);
    assert_eq!(store.aborted(), 0);

    // Read back through nautilus-parquet directly from the blob store.
    let mut files = Files::open(&*store, target).unwrap();
    files.load(&*store, &[0]).unwrap();
    let cols = read_all(&files, &*store, &["id".into(), "score".into()]).unwrap();
    let Values::Int64(ids) = &cols[0].values else { panic!() };
    assert_eq!(ids.len(), 1500);
    assert!(ids.iter().enumerate().all(|(i, v)| *v == i as i64));
    let Values::Float64(scores) = &cols[1].values else { panic!() };
    assert_eq!(scores.len(), 1500);
    assert!(cols[1].valid.iter().enumerate().all(|(i, v)| *v == u8::from(i % 4 != 0)));
}

#[test]
fn uncommitted_blob_upload_aborts_and_existing_target_is_refused() {
    let store = MemoryBlobStore::arc();
    let writer_handle: Arc<dyn BlobWriter> = Arc::new(SharedMemory(store.clone()));
    let target = "s3://bucket/results/aborted.parquet";

    let mut writer = FileWriter::new(target, writer_handle.clone());
    writer.open().unwrap();
    writer.add(Encoded::Table(RecordBatch::new_empty(Arc::new(Schema::empty())))).unwrap();
    drop(writer);
    assert!(store.keys().is_empty());
    assert_eq!(store.aborted(), 1);

    // Existing object is refused without overwriting it.
    store.put(target, Bytes::from_static(b"existing")).unwrap();
    let err = FileWriter::new(target, writer_handle.clone()).open().unwrap_err();
    assert_eq!(err.kind, ErrorKind::Invalid);
    assert!(err.message.contains("exists already"), "{err}");
    assert_eq!(store.get(target).unwrap(), Bytes::from_static(b"existing"));

    // Unsupported scheme is refused.
    let err = FileWriter::new("http://example.com/a.parquet", writer_handle).open().unwrap_err();
    assert_eq!(err.kind, ErrorKind::Unsupported);
}
