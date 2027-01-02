//! What the tests of nautilus-zarr and nautilus-parquet share: files on disk, the Python that writes and reads what
//! they are compared with, a loop over all cells of a source, and a process that is killed.
#![allow(dead_code, reason = "each test file uses a part")]

use std::io::{BufRead, BufReader, Write};
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;

use bytes::Bytes;
use nautilus_core::{Error, Fetch, ReadRange, Result, Source, Split, Values, Wanted};
use serde_json::Value;

/// Reads local files as the store does, and notes what was asked for.
#[derive(Default)]
pub struct Disk {
    /// Refuse to list folders, as an HTTP server does.
    pub is_remote: bool,
    pub reads: Mutex<Vec<ReadRange>>,
}

impl Fetch for Disk {
    fn read(&self, reads: &[ReadRange]) -> Result<Vec<Bytes>> {
        self.reads.lock().unwrap().extend_from_slice(reads);
        let read = |read: &ReadRange| {
            if read.range.as_ref().is_some_and(|r| r.start >= r.end) {
                return Ok(Bytes::new());
            }
            match (std::fs::read(&*read.object), &read.range) {
                (Ok(all), None) => Ok(Bytes::from(all)),
                (Ok(all), Some(range)) => {
                    let end = |byte: u64| (byte as usize).min(all.len());
                    Ok(Bytes::copy_from_slice(&all[end(range.start)..end(range.end)]))
                }
                (Err(_), None) => Ok(Bytes::new()),
                (Err(error), _) => Err(Error::io(format!("{}: {error}", read.object))),
            }
        };
        reads.iter().map(read).collect()
    }

    fn list(&self, address: &str) -> Result<Vec<(String, u64)>> {
        if self.is_remote {
            return Err(Error::unsupported(format!("{address}: cannot be listed")));
        }
        let path = Path::new(address);
        if path.is_file() {
            return Ok(vec![(address.to_string(), path.metadata()?.len())]);
        }
        let mut found = vec![];
        for entry in path.read_dir()? {
            let entry = entry?;
            if entry.path().is_file() {
                found.push((entry.path().display().to_string(), entry.metadata()?.len()));
            }
        }
        found.sort();
        Ok(found)
    }

    fn list_recursive(&self, address: &str) -> Result<Vec<(String, u64)>> {
        if self.is_remote {
            return Err(Error::unsupported(format!("{address}: cannot be listed")));
        }
        fn walk(dir: &Path, found: &mut Vec<(String, u64)>) -> Result<()> {
            for entry in dir.read_dir()? {
                let entry = entry?;
                let p = entry.path();
                if p.is_dir() {
                    walk(&p, found)?;
                } else if p.is_file() {
                    found.push((p.display().to_string(), entry.metadata()?.len()));
                }
            }
            Ok(())
        }
        let path = Path::new(address);
        if path.is_file() {
            return Ok(vec![(address.to_string(), path.metadata()?.len())]);
        }
        let mut found = vec![];
        walk(path, &mut found)?;
        found.sort();
        Ok(found)
    }

    fn folders(&self, address: &str) -> Result<Vec<String>> {
        if self.is_remote {
            return Err(Error::unsupported(format!("{address}: cannot be listed")));
        }
        let entries = Path::new(address).read_dir()?.collect::<std::io::Result<Vec<_>>>()?;
        let folders = entries.iter().filter(|entry| entry.path().is_dir());
        let mut names: Vec<_> = folders.map(|entry| entry.file_name().to_string_lossy().into_owned()).collect();
        names.sort();
        Ok(names)
    }
}

/// Runs a script of this folder's crate with the Python of the repository, which has numpy, pyarrow and zarr, and
/// returns what it prints. Fails with the script's own error.
pub fn python(script: &str, arguments: &[&Path]) -> String {
    let own = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.venv/bin/python");
    let program = std::env::var_os("PYO3_PYTHON").map_or(own, PathBuf::from);
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join(script);
    let mut command = Command::new(&program);
    command.arg("-B").arg(script).args(arguments);
    let output = command.output().unwrap_or_else(|e| {
        panic!("{}: {e}. Set PYO3_PYTHON, or make .venv as README.md says", program.display());
    });
    assert!(output.status.success(), "{command:?}\n{}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8(output.stdout).unwrap()
}

/// The cells of a column in the whole window, and which of them are there.
pub struct Whole {
    pub values: Values<'static>,
    pub valid: Vec<u8>,
}

/// The splits of all blocks.
pub fn splits(source: &dyn Source, wanted: &Wanted) -> Result<Vec<Split>> {
    source.splits(wanted, &source.outline(wanted)?)
}

/// Fetches and decodes all splits and puts the cells where they belong. Checks on the way what a decoder promises:
/// every cell once, no mask for a column whose schema has none, and no read larger than was paid for.
pub fn read_all(source: &dyn Source, disk: &dyn Fetch, columns: &[String]) -> Result<Vec<Whole>> {
    let wanted = Wanted { columns: columns.to_vec(), ..Wanted::default() };
    let window = source.grid().window();
    let cells = window.iter().product::<u64>() as usize;
    let schema: Vec<_> = columns.iter().map(|name| source.schema().column(name).unwrap()).collect();
    let mut whole: Vec<_> = schema
        .iter()
        .map(|column| {
            let value_type = nautilus_core::ValueType::from_arrow(&column.data_type).unwrap();
            Whole { values: Values::zeros(value_type, cells), valid: vec![1; cells] }
        })
        .collect();
    let mut seen = vec![0u8; cells];
    let mut decoder = source.decoder(&wanted)?;
    // All blocks of an item in one split, as a planner may join them.
    let mut joined: Vec<Split> = vec![];
    for split in splits(source, &wanted)? {
        match joined.last_mut().filter(|last| last.item == split.item) {
            Some(last) => {
                last.blocks.extend(split.blocks);
                last.reads.extend(split.reads);
            }
            None => joined.push(split),
        }
    }
    // Backwards, because no order is promised.
    for split in joined.iter().rev() {
        let bytes = fetch(disk, split)?;
        for index in (0..split.blocks.len()).rev() {
            decoder.decode(split, index, &bytes[split.reads_of(index)], &mut |chunk| {
                assert_eq!((chunk.item, chunk.block), (split.item, split.blocks[index]));
                assert_eq!(chunk.columns.len(), columns.len());
                let origin = source.grid().origin(chunk.item, chunk.block);
                for cell in 0..chunk.shape.cells() {
                    let place = chunk.shape.place(cell).plus(&chunk.offset);
                    let at = place.iter().zip(origin).zip(&window);
                    let at =
                        at.fold(0, |all, ((at, first), size)| all * *size as usize + first as usize + *at as usize);
                    seen[at] += 1;
                    for ((column, whole), schema) in chunk.columns.iter().zip(&mut whole).zip(&schema) {
                        let size = column.values.value_type().size();
                        assert_eq!(column.values.len(), chunk.shape.cells());
                        whole.values.as_bytes_mut()[at * size..][..size]
                            .copy_from_slice(&column.values.as_bytes()[cell * size..][..size]);
                        if let Some(valid) = &column.valid {
                            assert!(schema.missing, "{} has a mask", schema.name);
                            whole.valid[at] = valid[cell];
                        }
                    }
                }
                Ok(())
            })?;
        }
    }
    assert!(seen.iter().all(|times| *times == 1));
    Ok(whole)
}

/// The bytes of a split, as the runtime hands them to a decoder.
pub fn fetch(disk: &dyn Fetch, split: &Split) -> Result<Vec<Bytes>> {
    let bytes = disk.read(&split.reads)?;
    for (read, bytes) in split.reads.iter().zip(&bytes) {
        assert!(bytes.len() as u64 <= read.size, "{read:?} brought {} bytes", bytes.len());
    }
    Ok(bytes)
}

/// Compares a column with the files that Python wrote: `NAME.values` with the cells and `NAME.valid` with a byte per
/// cell. What stands in a missing cell is not compared.
pub fn assert_equal(whole: &Whole, expected: &Path, what: &str) {
    let values = std::fs::read(expected.with_extension("values")).unwrap();
    let valid = std::fs::read(expected.with_extension("valid")).unwrap();
    assert_eq!(whole.valid, valid, "{what}: missing cells");
    let size = whole.values.value_type().size();
    assert_eq!(whole.values.as_bytes().len(), values.len(), "{what}: length");
    for (at, (cell, expected)) in whole.values.as_bytes().chunks(size).zip(values.chunks(size)).enumerate() {
        assert!(valid[at] == 0 || cell == expected, "{what}: cell {at} is {cell:?}, not {expected:?}");
    }
}

/// The names in a list of a document.
pub fn names(list: &Value) -> Vec<String> {
    list.as_array().unwrap().iter().map(|name| name.as_str().unwrap().to_string()).collect()
}

/// Numbers that look random and are the same in every run.
pub struct Random(pub u64);

impl Random {
    pub fn below(&mut self, end: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % end
    }
}

const TARGET: &str = "NAUTILUS_TEST_TARGET";

/// Says to the process that waits in [`killed_after`] that one more step is done.
pub fn step() {
    let mut out = std::io::stdout();
    out.write_all(b"step\n").and_then(|()| out.flush()).unwrap();
}

/// In a process that [`killed_after`] started, the output that it is to write.
pub fn target_of_child() -> Option<PathBuf> {
    std::env::var_os(TARGET).map(PathBuf::from)
}

/// Runs the test `name` of this program in a process of its own, which writes `target` and calls [`step`] on the way.
/// Kills it `delay` after `steps` steps, so that it dies wherever it then is.
pub fn killed_after(name: &str, target: &Path, steps: usize, delay: std::time::Duration) {
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name, "--nocapture"])
        .env(TARGET, target)
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    // Kept until the process is dead: without a reader its next step would be a panic, which cleans up.
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines().map_while(|line| line.ok());
    let steps_done = lines.by_ref().filter(|line| line.ends_with("step")).take(steps).count();
    std::thread::sleep(delay);
    // Fails if the process has ended.
    let _ = child.kill();
    let status = child.wait().unwrap();
    assert_eq!(steps_done, steps, "the process ended too early");
    assert!(status.success() || status.signal() == Some(9), "{status}");
}
