//! Numbers the values of a key in the order in which they are found.
//!
//! The numbers are the slots of a state, so its parts are arrays without gaps whatever the values are. DataFusion does
//! the same, and it lets the kernels of all other layouts fold these too.

use crate::kernels::Kept;

/// The hash of a key. Its first bits choose the bucket and the ones after them the place in a table, so the keys of one
/// bucket spread over a whole table too. Every process must find the same.
fn hash(key: u64) -> u64 {
    // The first step of `fmix64` of MurmurHash3 twice, so that keys with a pattern, such as multiples of a number,
    // fill all buckets alike.
    let mixed = (key ^ (key >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
    (mixed ^ (mixed >> 33)).wrapping_mul(0xc4ce_b9fe_1a85_ec53)
}

/// The bucket of a key, of this many: a power of two that is at most [`MOST_BUCKETS`].
pub(crate) fn bucket(key: u64, buckets: u32) -> u32 {
    ((hash(key) >> (64 - BUCKET_BITS)) as u32 * buckets) >> BUCKET_BITS
}

/// The most buckets that there can be.
pub(crate) const MOST_BUCKETS: u32 = 1 << BUCKET_BITS;
/// The bits of a hash that are for the bucket. A table does not look at them.
const BUCKET_BITS: u32 = 8;

/// The divisions of a bucket that is written out. ClickHouse has as many parts of a table that it writes to disk.
pub(crate) const DIVISIONS: usize = 256;

/// The division of a key. Its bits of the hash are neither those of the bucket nor the ones that a table uses, so the keys
/// of one division spread over a whole table.
pub(crate) fn division(key: u64) -> usize {
    (hash(key) >> 16) as usize % DIVISIONS
}

/// A hash table with open addressing, which ClickHouse and DuckDB use too: a key whose place is taken goes to the next
/// free one.
pub(crate) struct Table {
    /// One more than the slot of the key at each place, and 0 for a free one. At most half of them are taken, and their
    /// number is a power of two.
    places: Vec<u32>,
    /// The key of each slot.
    keys: Vec<u64>,
}

impl Table {
    /// Bytes for each key at most, those of the keys not included: the places double when half of them are taken.
    pub(crate) const BYTES_PER_KEY: usize = 4 * size_of::<u32>();

    /// An empty table with room for this many keys. Its places grow with what is found, because all of them are written.
    pub(crate) fn with_capacity(keys: usize) -> Table {
        Table { places: vec![], keys: Vec::with_capacity(keys) }
    }

    pub(crate) fn len(&self) -> usize {
        self.keys.len()
    }

    pub(crate) fn keys(&self) -> &[u64] {
        &self.keys
    }

    pub(crate) fn into_keys(self) -> Vec<u64> {
        self.keys
    }

    /// Forgets all keys and keeps the memory.
    pub(crate) fn clear(&mut self) {
        self.places.fill(0);
        self.keys.clear();
    }

    fn place(&self, key: u64) -> usize {
        (hash(key) << BUCKET_BITS >> (64 - self.places.len().ilog2())) as usize
    }

    /// Writes into `out` the slot of each kept key. A key that is new gets the next slot. One that is not kept has the slot
    /// of the key before it, so that it does not end a run, and the first ones have 0. Returns the number of runs of one
    /// key.
    ///
    /// A key that follows itself is not looked up again, as in ClickHouse: in logs and other records that arrive in
    /// some order most do. In the page views of `benchmarks/cluster/` it is 82 to 92 of 100 addresses.
    pub(crate) fn number(&mut self, keys: &[u64], kept: Kept<'_>, out: &mut Vec<u32>) -> usize {
        out.clear();
        let (mut runs, mut last) = (0, None);
        let mut slot = |table: &mut Table, key: u64, kept: bool| match last {
            Some((before, slot)) if !kept || before == key => slot,
            None if !kept => 0,
            _ => {
                runs += 1;
                let slot = table.slot(key);
                last = Some((key, slot));
                slot
            }
        };
        self.make_room(keys.len());
        match kept {
            None => out.extend(keys.iter().map(|&key| slot(self, key, true))),
            Some(kept) => out.extend(keys.iter().zip(kept).map(|(&key, &kept)| slot(self, key, kept != 0))),
        }
        runs
    }

    fn slot(&mut self, key: u64) -> u32 {
        let mut place = self.place(key);
        loop {
            match self.places[place] {
                0 => {
                    self.keys.push(key);
                    self.places[place] = self.keys.len() as u32;
                    return self.keys.len() as u32 - 1;
                }
                next if self.keys[next as usize - 1] == key => return next - 1,
                _ => place = (place + 1) & (self.places.len() - 1),
            }
        }
    }

    /// Makes sure that this many more keys take at most half of the places.
    fn make_room(&mut self, more: usize) {
        let places = (2 * (self.keys.len() + more)).next_power_of_two();
        if places <= self.places.len() {
            return;
        }
        // The old places go first: all that they say follows from the keys.
        self.places = vec![];
        self.places = vec![0; places];
        for slot in 0..self.keys.len() {
            let mut place = self.place(self.keys[slot]);
            while self.places[place] != 0 {
                place = (place + 1) & (places - 1);
            }
            self.places[place] = slot as u32 + 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Keys with the patterns that real numbers have.
    fn patterns() -> [Vec<u64>; 5] {
        let of = |key: &dyn Fn(u64) -> u64| (0..100_000).map(key).collect();
        [
            of(&|n| n),
            of(&|n| n * 1000),
            of(&|n| n << 32),
            of(&|n| (n as i64 - 50_000) as u64),
            of(&|n| n.wrapping_mul(0x9e37_79b9_7f4a_7c15)),
        ]
    }

    #[test]
    fn every_key_has_one_slot_in_the_order_in_which_it_was_found() {
        for keys in patterns() {
            let (mut table, mut slots) = (Table::with_capacity(0), vec![]);
            let twice: Vec<u64> = keys.iter().flat_map(|&key| [key, key]).collect();
            for (piece, at) in twice.chunks(1000).zip((0..).step_by(500)) {
                table.number(piece, None, &mut slots);
                assert!(slots.iter().zip(0..).all(|(&slot, in_piece)| slot == at + in_piece / 2));
            }
            assert_eq!(table.keys(), keys);
            assert!(table.places.len() * size_of::<u32>() <= keys.len() * Table::BYTES_PER_KEY);
            table.clear();
            table.number(&keys[..4], Some(&[0, 1, 0, 1]), &mut slots);
            assert_eq!((slots, table.into_keys()), (vec![0, 0, 0, 1], vec![keys[1], keys[3]]));
        }
    }

    #[test]
    fn a_dropped_key_has_no_slot_and_ends_no_run() {
        let (mut table, mut slots) = (Table::with_capacity(0), vec![]);
        let runs = table.number(&[9, 5, 7, 5, 5, 8, 6], Some(&[0, 1, 0, 1, 1, 0, 1]), &mut slots);
        assert_eq!((runs, slots, table.into_keys()), (2, vec![0, 0, 0, 0, 0, 0, 1], vec![5, 6]));
    }

    #[test]
    fn keys_with_a_pattern_fill_all_buckets_alike() {
        for keys in patterns() {
            for buckets in [1, 2, 64, MOST_BUCKETS] {
                let mut found = vec![0; buckets as usize];
                keys.iter().for_each(|&key| found[bucket(key, buckets) as usize] += 1);
                let even = keys.len() / buckets as usize;
                assert!(found.iter().all(|&found| found * 4 > even * 3 && found * 4 < even * 5), "{found:?}");
            }
            let mut found = vec![0; DIVISIONS];
            keys.iter().for_each(|&key| found[division(key)] += 1);
            assert!(found.iter().all(|&found| (250..550).contains(&found)), "{found:?}");
        }
    }
}
