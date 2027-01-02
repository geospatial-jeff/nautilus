//! What a process keeps of the bytes that it has read.

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use nautilus_core::lock;
use nautilus_store::Loaded;

/// Of which version of an object the bytes are.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Version {
    /// The one with this `ETag`. Its bytes never change, so they are good for every later run.
    Known(Arc<str>),
    /// Whatever the object had in the run of this number. A later run cannot know whether it still has it.
    Run(u64),
}

/// What a value is found by.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    pub(crate) object: Arc<str>,
    pub(crate) version: Version,
    /// `None` for the whole object.
    pub(crate) range: Option<Range<u64>>,
}

/// A value of at most this size is copied when it is kept. It can be a slice of what the connection has read at once,
/// which is up to 400 KB, and would keep all of that in memory.
const COPIED_BYTES: usize = 512 << 10;

/// The values that a process keeps, which outlive its runs. It never holds more than the capacity, and the value that
/// was used longest ago goes first.
pub struct Kept {
    capacity: u64,
    values: Mutex<Lru>,
}

impl Kept {
    /// For at most `capacity` bytes. With 0 nothing is kept.
    pub fn new(capacity: u64) -> Kept {
        Kept { capacity, values: Mutex::default() }
    }

    /// The most that this will hold.
    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    /// What it holds now.
    pub fn bytes(&self) -> u64 {
        lock(&self.values).bytes
    }

    pub(crate) fn get(&self, key: &Key) -> Option<Loaded> {
        lock(&self.values).get(key)
    }

    pub(crate) fn add(&self, key: Key, mut loaded: Loaded) {
        // Empty values (e.g. absent Zarr chunks) would consume map entries without counting toward `bytes`
        // and never be evicted; oversized values would evict everything and then themselves.
        if loaded.bytes.is_empty() || loaded.bytes.len() as u64 > self.capacity || self.capacity == 0 {
            return;
        }
        if loaded.bytes.len() <= COPIED_BYTES {
            loaded.bytes = Bytes::copy_from_slice(&loaded.bytes);
        }
        let mut values = lock(&self.values);
        values.add(key, loaded);
        while values.bytes > self.capacity {
            values.remove_oldest();
        }
    }
}

/// Values in the order in which they were last used.
#[derive(Default)]
struct Lru {
    /// Each with the time of its last use.
    values: HashMap<Key, (Loaded, u64)>,
    by_use: BTreeMap<u64, Key>,
    /// Counts the uses.
    now: u64,
    bytes: u64,
}

impl Lru {
    fn get(&mut self, key: &Key) -> Option<Loaded> {
        let (loaded, used) = self.values.get_mut(key)?;
        self.now += 1;
        if let Some(key) = self.by_use.remove(used) {
            self.by_use.insert(self.now, key);
        }
        *used = self.now;
        Some(loaded.clone())
    }

    fn add(&mut self, key: Key, loaded: Loaded) {
        self.now += 1;
        self.bytes += loaded.bytes.len() as u64;
        self.by_use.insert(self.now, key.clone());
        if let Some((before, used)) = self.values.insert(key, (loaded, self.now)) {
            self.bytes -= before.bytes.len() as u64;
            self.by_use.remove(&used);
        }
    }

    fn remove_oldest(&mut self) {
        let Some((_, key)) = self.by_use.pop_first() else { return };
        if let Some((loaded, _)) = self.values.remove(&key) {
            self.bytes -= loaded.bytes.len() as u64;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(name: &str) -> Key {
        Key { object: name.into(), version: Version::Known("1".into()), range: None }
    }

    fn value(bytes: usize) -> Loaded {
        Loaded { bytes: vec![7; bytes].into(), version: None }
    }

    #[test]
    fn what_was_used_longest_ago_goes_first() {
        let kept = Kept::new(30);
        for name in ["a", "b", "c"] {
            kept.add(key(name), value(10));
        }
        assert_eq!(kept.get(&key("a")), Some(value(10)));
        kept.add(key("d"), value(10));
        let held = ["a", "b", "c", "d"].map(|name| kept.get(&key(name)).is_some());
        assert_eq!((held, kept.bytes()), ([true, false, true, true], 30));
        // Again under the same key: in place of the first and not beside it.
        kept.add(key("d"), value(4));
        assert_eq!(kept.bytes(), 24);
    }

    #[test]
    fn what_does_not_fit_drives_nothing_out() {
        let kept = Kept::new(10);
        kept.add(key("a"), value(10));
        kept.add(key("b"), value(11));
        assert!(kept.get(&key("a")).is_some() && kept.get(&key("b")).is_none());
        let none = Kept::new(0);
        none.add(key("a"), value(0));
        assert!(none.get(&key("a")).is_none());
    }

    #[test]
    fn a_version_and_a_run_are_told_apart() {
        let kept = Kept::new(10);
        let of = |version| Key { version, ..key("a") };
        kept.add(of(Version::Run(1)), value(5));
        assert!(kept.get(&of(Version::Run(2))).is_none() && kept.get(&key("a")).is_none());
    }

    #[test]
    fn a_small_value_does_not_keep_the_buffer_that_it_was_read_in() {
        let kept = Kept::new(1 << 20);
        let read = Bytes::from(vec![7; 1 << 18]);
        kept.add(key("a"), Loaded { bytes: read.slice(..10), version: None });
        assert!(read.try_into_mut().is_ok(), "nobody else has the buffer");
    }
}
