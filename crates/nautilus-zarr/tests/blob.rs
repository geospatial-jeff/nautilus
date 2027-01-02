//! Blob-store-first Zarr v3 writing tests using an in-memory shared blob store.

mod common;

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use arrow::array::{ArrayRef, StringArray};
use bytes::Bytes;
use common::read_all;
use nautilus_core::{
    Axis, BlobUpload, BlobWriter, BlockGrid, Column, Encoded, Error, ErrorKind, Fetch, Lease, ReadRange, Result,
    ResultData, ResultPart, Sink, ValueType, Values,
};
use nautilus_zarr::{Group, GroupWriter};

#[derive(Debug, Default)]
struct MemoryBlobStore {
    objects: Mutex<BTreeMap<String, Bytes>>,
}

impl MemoryBlobStore {
    fn arc() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn keys(&self) -> Vec<String> {
        self.objects.lock().unwrap().keys().cloned().collect()
    }

    fn put_raw(&self, uri: &str, bytes: &'static [u8]) {
        self.objects.lock().unwrap().insert(uri.to_string(), Bytes::from_static(bytes));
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

    fn start_upload(&self, uri: &str) -> Result<Box<dyn BlobUpload>> {
        Err(Error::unsupported(format!("{uri}: streaming upload not needed for Zarr")))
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
        let prefix = format!("{}/", address.trim_end_matches('/'));
        Ok(objects.iter().filter(|(k, _)| k.starts_with(&prefix)).map(|(k, v)| (k.clone(), v.len() as u64)).collect())
    }

    fn folders(&self, address: &str) -> Result<Vec<String>> {
        Err(Error::unsupported(format!("{address}: blob store has no folders")))
    }
}

fn axis(cells: u64, block: u64) -> Axis {
    Axis { starts: (0..cells.div_ceil(block)).map(|at| at * block).chain([cells]).collect() }
}

fn arrays() -> Vec<(String, ValueType)> {
    vec![("mean".to_string(), ValueType::Float32), ("count".to_string(), ValueType::Int64)]
}

fn part(grid: &BlockGrid, group: u32, block: u32) -> ResultPart {
    let shape = grid.shape(0, block);
    let first = (group * grid.blocks() + block) as usize * 100;
    let mean: Vec<f32> = (first..first + shape.cells()).map(|n| n as f32 / 2.0).collect();
    let valid: Vec<u8> = (first..first + shape.cells()).map(|n| u8::from(n % 5 != 0)).collect();
    let count: Vec<i64> = (first..first + shape.cells()).map(|n| n as i64).collect();
    let columns = vec![
        Column { valid: Some(valid.into()), ..Column::dense(Values::Float32(mean.into()), shape.len()) },
        Column::dense(Values::Int64(count.into()), shape.len()),
    ];
    ResultPart { data: ResultData::Block { group, block, shape, columns }, lease: Lease::none() }
}

#[test]
fn workers_write_zarr_chunks_directly_to_blob_store_and_consolidated_metadata_opens() {
    let store = MemoryBlobStore::arc();
    let writer_handle: Arc<dyn BlobWriter> = store.clone();
    let target = "s3://bucket/results/ndvi.zarr";
    let grid = Arc::new(BlockGrid { axes: vec![axis(10, 4), axis(12, 5)], item_axis: None });
    let dimensions = ["y".to_string(), "x".to_string()];
    let months: ArrayRef = Arc::new(StringArray::from(vec!["2024-01", "2024-02"]));
    let keys = vec![("month".to_string(), months)];

    // Process 0 opens the sink.
    let mut writer = GroupWriter::new(target, writer_handle.clone(), &keys, 2, &grid, &dimensions, &arrays()).unwrap();
    writer.open().unwrap();
    assert!(store.exists("s3://bucket/results/ndvi.zarr/.nautilus-writing").unwrap());
    assert!(!store.exists("s3://bucket/results/ndvi.zarr/zarr.json").unwrap());

    // Process 1 (worker) has an unopened GroupWriter and encodes via encoder_elsewhere().
    let worker_sink = GroupWriter::new(target, writer_handle, &keys, 2, &grid, &dimensions, &arrays()).unwrap();
    let mut local_encoder = writer.encoder().unwrap();
    let mut worker_encoder = worker_sink.encoder_elsewhere().unwrap();

    let mut total_chunk_bytes = 0u64;
    for group in 0..2u32 {
        for block in 0..grid.blocks() {
            let p = part(&grid, group, block);
            let encoded = if (group + block) % 2 == 0 {
                local_encoder.encode(p).unwrap()
            } else {
                // Worker writes directly to S3 and sends only a small Written receipt (never Files!).
                let receipt = worker_encoder.encode(p).unwrap();
                assert!(matches!(receipt, Encoded::Written { .. }), "expected Written receipt, got {receipt:?}");
                local_encoder.store(receipt).unwrap()
            };
            let Encoded::Written { bytes, .. } = &encoded else { panic!("{encoded:?}") };
            total_chunk_bytes += *bytes;
            writer.add(encoded).unwrap();
        }
    }
    assert!(total_chunk_bytes > 0);
    // Still not visible as a Zarr group before commit().
    assert!(!store.exists("s3://bucket/results/ndvi.zarr/zarr.json").unwrap());

    writer.commit().unwrap();
    // Root zarr.json published, marker removed.
    assert!(store.exists("s3://bucket/results/ndvi.zarr/zarr.json").unwrap());
    assert!(!store.exists("s3://bucket/results/ndvi.zarr/.nautilus-writing").unwrap());

    // Open back through Group::open_for with folders() unsupported (uses consolidated_metadata).
    let used = ["mean".to_string(), "count".to_string()];
    let group = Group::open_for(&*store, target, &used, None).unwrap();
    let whole = read_all(&group, &*store, &used).unwrap();
    let Values::Float32(means) = &whole[0].values else { panic!() };
    let Values::Int64(counts) = &whole[1].values else { panic!() };
    assert_eq!(means.len(), 2 * 10 * 12);
    assert_eq!(counts.len(), 2 * 10 * 12);
    // Verify missing NaN mask preserved on mean and all counts valid.
    assert!(whole[0].valid.contains(&0));
    assert!(whole[1].valid.iter().all(|&v| v == 1));
}

#[test]
fn killed_run_marker_is_recovered_but_unrelated_objects_are_never_deleted() {
    let store = MemoryBlobStore::arc();
    let writer_handle: Arc<dyn BlobWriter> = store.clone();
    let target = "s3://bucket/results/run.zarr";
    let grid = Arc::new(BlockGrid { axes: vec![axis(8, 4), axis(8, 4)], item_axis: None });
    let dimensions = ["y".to_string(), "x".to_string()];

    // Case 1: unrelated objects exist under the target prefix without `.nautilus-writing`.
    store.put_raw("s3://bucket/results/run.zarr/important.txt", b"keep me");
    let mut writer = GroupWriter::new(target, writer_handle.clone(), &[], 1, &grid, &dimensions, &arrays()).unwrap();
    let err = writer.open().unwrap_err();
    assert_eq!(err.kind, ErrorKind::Invalid);
    assert!(err.message.contains("exists already"), "{err}");
    assert!(store.exists("s3://bucket/results/run.zarr/important.txt").unwrap());

    // Case 2: leftover from a killed Nautilus run (`.nautilus-writing` present, no root `zarr.json`).
    store.put_raw("s3://bucket/results/run.zarr/.nautilus-writing", b"");
    store.put_raw("s3://bucket/results/run.zarr/mean/c/0/0", b"stale");
    let mut writer = GroupWriter::new(target, writer_handle.clone(), &[], 1, &grid, &dimensions, &arrays()).unwrap();
    writer.open().unwrap();
    // Stale objects were cleaned up and only the fresh marker remains.
    assert_eq!(store.keys(), vec!["s3://bucket/results/run.zarr/.nautilus-writing".to_string()]);

    // Dropping an uncommitted writer cleans up the prefix completely.
    drop(writer);
    assert!(store.keys().is_empty());

    // Case 3: committed group (`zarr.json` exists) is refused even if a marker were somehow present.
    store.put_raw("s3://bucket/results/run.zarr/zarr.json", b"{}");
    let mut writer = GroupWriter::new(target, writer_handle, &[], 1, &grid, &dimensions, &arrays()).unwrap();
    let err = writer.open().unwrap_err();
    assert_eq!(err.kind, ErrorKind::Invalid);
    assert!(err.message.contains("exists already"), "{err}");
}
