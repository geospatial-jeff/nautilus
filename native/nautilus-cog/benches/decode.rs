//! Thread time of the decoder against the loop of the probe that the engine was designed from, on real tiles.
//!
//!     TARGETS_DATA=... cargo bench -p nautilus-cog
//!
//! Both turn the same bytes, already in memory, into the pixels of red, nir and scl of a scene of the season, in turns
//! on one thread. The decoder does what the probe does not: it checks the bytes and looks for missing pixels.

use std::fs::File;
use std::hint::black_box;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{ArrayRef, RecordBatch, StringArray};
use bytes::Bytes;
use nautilus_cog::Stack;
use nautilus_core::plan::Window;
use nautilus_core::{Error, Fetch, ReadRange, Result, Source, Wanted};

const ROUNDS: usize = 15;

/// The probe's decoder, as it was.
struct Probe(libdeflater::Decompressor);

impl Probe {
    fn u16(&mut self, input: &[u8], out: &mut [u16], width: usize) {
        // SAFETY: any bytes are a u16, and the slice covers exactly the same memory.
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 2) };
        let n = self.0.zlib_decompress(input, bytes).expect("inflate");
        assert_eq!(n, bytes.len());
        for row in out.chunks_exact_mut(width) {
            let mut left = 0u16;
            for v in row {
                left = left.wrapping_add(*v);
                *v = left;
            }
        }
    }
    fn u8(&mut self, input: &[u8], out: &mut [u8], width: usize) {
        let n = self.0.zlib_decompress(input, out).expect("inflate");
        assert_eq!(n, out.len());
        for row in out.chunks_exact_mut(width) {
            let mut left = 0u8;
            for v in row {
                left = left.wrapping_add(*v);
                *v = left;
            }
        }
    }
}

struct Files;

impl Fetch for Files {
    fn read(&self, reads: &[ReadRange]) -> Result<Vec<Bytes>> {
        let read = |read: &ReadRange| {
            let mut bytes = vec![0; read.size as usize];
            let from = read.range.as_ref().map_or(0, |range| range.start);
            let read = File::open(&*read.object)?.read_at(&mut bytes, from)?;
            bytes.truncate(read);
            Ok(bytes.into())
        };
        reads.iter().map(read).collect()
    }
    fn list(&self, _: &str) -> Result<Vec<(String, u64)>> {
        Err(Error::unsupported("listing"))
    }
}

/// Seconds that this thread has spent computing.
fn thread_time() -> f64 {
    let mut time = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: the clock exists on macOS and Linux, and `time` is a valid place for the answer.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut time) };
    time.tv_sec as f64 + time.tv_nsec as f64 / 1e9
}

fn timed(work: impl FnOnce()) -> f64 {
    let start = thread_time();
    work();
    thread_time() - start
}

/// The smallest is what the work takes when other programs do not push it to a slow core or out of the cache.
fn smallest(values: Vec<f64>) -> f64 {
    values.into_iter().fold(f64::INFINITY, f64::min)
}

fn main() {
    let Ok(folder) = std::env::var("TARGETS_DATA") else {
        println!("nothing measured: TARGETS_DATA must name the folder with the season's files");
        return;
    };
    let folder = Path::new(&folder).join("s2");
    let manifest = std::fs::read(folder.join("manifest-S.json")).unwrap();
    let manifest: serde_json::Value = serde_json::from_slice(&manifest).unwrap();
    let names = ["red", "nir", "scl"].map(String::from);
    // The mirror holds these tiles of every scene.
    let window = Window { row: 4096, column: 4096, height: 2048, width: 4096 };
    let mut total = (0., 0.);
    for scene in manifest["scenes"].as_array().unwrap().iter().step_by(4) {
        let column = |band: &String| {
            let path = folder.join("mirror").join(scene["bands"][band]["key"].as_str().unwrap());
            (band.clone(), Arc::new(StringArray::from(vec![path.to_str().unwrap().to_string()])) as ArrayRef)
        };
        let items = RecordBatch::try_from_iter(names.iter().map(column)).unwrap();
        let stack = Stack::open(&Files, &items, &names, window, "red").unwrap();
        let wanted = Wanted { columns: names.to_vec() };
        let splits = stack.splits(&wanted).unwrap();
        let bytes: Vec<_> = splits.iter().map(|split| Files.read(&split.reads).unwrap()).collect();

        let mut decoder = stack.decoder(&wanted).unwrap();
        let mut ours = || {
            for (split, bytes) in splits.iter().zip(&bytes) {
                let each = &mut |chunk: &nautilus_core::Chunk<'_>| {
                    black_box(chunk);
                    Ok(())
                };
                decoder.decode(split, bytes, each).unwrap();
            }
        };
        let mut probe = Probe(libdeflater::Decompressor::new());
        let (mut red, mut nir, mut scl) = (vec![0; 1 << 20], vec![0; 1 << 20], vec![0; 1 << 18]);
        let mut theirs = || {
            for bytes in &bytes {
                probe.u16(&bytes[0], &mut red, 1024);
                probe.u16(&bytes[1], &mut nir, 1024);
                probe.u8(&bytes[2], &mut scl, 512);
                black_box((&red, &nir, &scl));
            }
        };
        let (mut a, mut b) = (vec![], vec![]);
        for round in 0..ROUNDS {
            // Who goes first changes, because the second finds the bytes in the cache.
            if round % 2 == 0 {
                a.push(timed(&mut ours));
                b.push(timed(&mut theirs));
            } else {
                b.push(timed(&mut theirs));
                a.push(timed(&mut ours));
            }
        }
        let (a, b) = (smallest(a), smallest(b));
        let cells = (window.height * window.width) as f64;
        println!(
            "{}: decoder {:.2} ns a cell, probe {:.2}, ratio {:.3}",
            scene["id"].as_str().unwrap(),
            a / cells * 1e9,
            b / cells * 1e9,
            a / b
        );
        total = (total.0 + a, total.1 + b);
    }
    println!("all scenes: {:.3} times the probe; may be 1.05", total.0 / total.1);
}
