//! Hash-table reduction for general grouping keys: arbitrary-range integers, strings (`Utf8` / `LargeUtf8`),
//! dates/timestamps (`Date32` / `Date64` / `Timestamp`), multi-column composite keys, and explicit `drop_nulls`.
//!
//! Three open-addressed flat tables replace `std::collections::HashMap<Box<[u8]>, u32>` (SipHash + per-key heap
//! pointer chasing):
//!
//! - [`FlatU64Table`]: keys that pack into `u64` — single wide integers (`IPNetworkID`), fixed-width composites
//!   (`(RegionID, OS, IsMobile)`), and mixed string+integer composites where range-bounded integers + per-column
//!   `StringDict` `u32` IDs fit in 64 bits (such as `(hvfhs_license_num, PULocationID, DOLocationID)` = 50 bits).
//! - [`FlatU128Table`]: fixed-width or dict-interned composite keys spanning 65–128 bits (`(i64, i64)`,
//!   `(Utf8, i32, i32)` without range stats, `(Timestamp, Utf8)`), stored inline in 24-byte entries with zero arena
//!   chasing.
//! - [`FlatBytesTable`]: fallback for single-column strings, >128-bit composites, and `Axis`/`Raster` keys, backed
//!   by a contiguous byte arena (`Vec<u8>`) and a word-at-a-time 64-bit hash.

use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Date32Array, Date64Array, Float32Array, Float64Array, Int8Array,
    Int16Array, Int32Array, Int64Array, LargeStringBuilder, RecordBatch, StringBuilder, TimestampMicrosecondArray,
    TimestampMillisecondArray, TimestampNanosecondArray, TimestampSecondArray, UInt8Array, UInt16Array, UInt32Array,
    UInt64Array,
};
use arrow::buffer::{BooleanBuffer, NullBuffer};
use arrow::compute::take;
use arrow::datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit};
use nautilus_core::physical::{Function, HashKeyPart, KeyLayout, Labels, ReductionSpec};
use nautilus_core::{Error, Lease, Rank, Reduction, Result, ResultData, ResultPart, State, Strip, ValueType, Values};

use crate::kernels::{self, Slots};
use crate::{Kind, Layout, Part, Source, finishing_order};

/// Conservative baseline memory budget per open group for planner estimation (1 MiB).
pub(crate) const HASH_STATE_BASELINE: u64 = 1 << 20;

const EMPTY: u32 = u32::MAX;
const INITIAL_CAP: usize = 64;

/// Returns whether a `Place::Whole` reduction should use [`HashFold`] instead of the flat-array [`Fold`](crate::Fold).
pub(crate) fn should_use_hash(spec: &ReductionSpec) -> bool {
    spec.keys.iter().any(|(_, k)| matches!(k, KeyLayout::Hash(_)))
        || spec.keys.len() > 1
        || (!spec.drop_nulls && !spec.keys.is_empty())
}

/// Converts a `ReductionSpec`'s within-split keys into [`HashKeyPart`]s and their Arrow schema.
pub(crate) fn hash_parts(spec: &ReductionSpec) -> Result<(Vec<HashKeyPart>, SchemaRef)> {
    let mut parts = Vec::with_capacity(spec.keys.len());
    let mut fields = Vec::with_capacity(spec.keys.len());
    for (name, layout) in &spec.keys {
        let part = match layout {
            KeyLayout::Hash(part) => part.clone(),
            KeyLayout::Range { column, value_type, .. } => {
                HashKeyPart::Cell { column: *column, value_type: *value_type }
            }
            KeyLayout::Axis { dimension, values, .. } => {
                HashKeyPart::Axis { dimension: *dimension, values: values.clone() }
            }
            KeyLayout::Raster(labels) => HashKeyPart::Raster(labels.clone()),
            KeyLayout::Cell { .. } => {
                return Err(Error::unsupported(format!("the scan cannot hold a value per {name}")));
            }
        };
        let dt = part.data_type();
        check_supported_key_type(name, &dt)?;
        fields.push(Field::new(name, dt, !spec.drop_nulls));
        parts.push(part);
    }
    Ok((parts, Arc::new(Schema::new(fields))))
}

fn check_supported_key_type(name: &str, dt: &DataType) -> Result<()> {
    match dt {
        DataType::Boolean
        | DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Float32
        | DataType::Float64
        | DataType::Date32
        | DataType::Date64
        | DataType::Timestamp(_, _)
        | DataType::Utf8
        | DataType::LargeUtf8 => Ok(()),
        other => Err(Error::unsupported(format!("group_by: unsupported key type {other} for {name}"))),
    }
}

// ---------------------------------------------------------------------------
// Fast non-cryptographic hashes
// ---------------------------------------------------------------------------

#[inline(always)]
fn hash_u64(k: u64) -> usize {
    let mut h = k.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= h >> 32;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (h ^ (h >> 29)) as usize
}

#[inline(always)]
fn hash_u128(lo: u64, hi: u64) -> usize {
    hash_u64(lo ^ hi.wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

#[inline(always)]
fn hash_bytes(bytes: &[u8]) -> u64 {
    const K: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut h = (bytes.len() as u64).wrapping_mul(K);
    let (chunks, rest) = bytes.as_chunks::<8>();
    for c in chunks {
        let w = u64::from_le_bytes(*c);
        h = (h ^ w).wrapping_mul(K);
        h ^= h >> 32;
    }
    if rest.len() >= 4 {
        let w = u32::from_le_bytes([rest[0], rest[1], rest[2], rest[3]]) as u64;
        h = (h ^ w).wrapping_mul(K);
        for &b in &rest[4..] {
            h = (h ^ (b as u64)).wrapping_mul(K);
        }
    } else {
        for &b in rest {
            h = (h ^ (b as u64)).wrapping_mul(K);
        }
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^ (h >> 33)
}

#[inline(always)]
fn canon_f32(x: f32) -> u32 {
    if x.is_nan() {
        f32::NAN.to_bits()
    } else if x == 0.0 {
        0
    } else {
        x.to_bits()
    }
}

#[inline(always)]
fn canon_f64(x: f64) -> u64 {
    if x.is_nan() {
        f64::NAN.to_bits()
    } else if x == 0.0 {
        0
    } else {
        x.to_bits()
    }
}

/// 50% max load factor keeps linear probing at ~1.15 average probes with minimal branch mispredictions.
#[inline(always)]
fn should_grow(next_len: usize, cap: usize) -> bool {
    next_len * 2 > cap
}

// ---------------------------------------------------------------------------
// Tier 1: Flat open-addressed u64 hash table
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct U64Entry {
    key: u64,
    slot: u32,
}

struct FlatU64Table {
    entries: Vec<U64Entry>,
    mask: usize,
    distinct: Vec<u64>,
    /// Dedicated slot for `NULL` when grouping by a single 64-bit key with `drop_nulls == false`.
    null_slot: Option<u32>,
}

impl FlatU64Table {
    fn new() -> Self {
        FlatU64Table {
            entries: vec![U64Entry { key: 0, slot: EMPTY }; INITIAL_CAP],
            mask: INITIAL_CAP - 1,
            distinct: Vec::new(),
            null_slot: None,
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.distinct.len()
    }

    fn bytes(&self) -> u64 {
        (self.entries.capacity() * size_of::<U64Entry>() + self.distinct.capacity() * size_of::<u64>()) as u64
    }

    #[inline(always)]
    fn get_or_insert(&mut self, key: u64) -> u32 {
        let mut idx = hash_u64(key) & self.mask;
        loop {
            let e = self.entries[idx];
            if e.key == key && e.slot != EMPTY {
                return e.slot;
            }
            if e.slot == EMPTY {
                return self.insert_at(idx, key);
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[cold]
    #[inline(never)]
    fn insert_at(&mut self, idx: usize, key: u64) -> u32 {
        let slot = self.distinct.len() as u32;
        if should_grow(self.distinct.len() + 1, self.entries.len()) {
            self.grow();
            let mut i = hash_u64(key) & self.mask;
            while self.entries[i].slot != EMPTY {
                i = (i + 1) & self.mask;
            }
            self.entries[i] = U64Entry { key, slot };
        } else {
            self.entries[idx] = U64Entry { key, slot };
        }
        self.distinct.push(key);
        slot
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self) {
        let new_cap = (self.entries.len() * 2).max(INITIAL_CAP);
        let new_mask = new_cap - 1;
        let mut next = vec![U64Entry { key: 0, slot: EMPTY }; new_cap];
        for e in &self.entries {
            if e.slot != EMPTY {
                let mut i = hash_u64(e.key) & new_mask;
                while next[i].slot != EMPTY {
                    i = (i + 1) & new_mask;
                }
                next[i] = *e;
            }
        }
        self.entries = next;
        self.mask = new_mask;
    }

    #[inline]
    fn get_or_insert_null(&mut self) -> u32 {
        if let Some(s) = self.null_slot {
            return s;
        }
        let slot = self.distinct.len() as u32;
        self.distinct.push(0);
        self.null_slot = Some(slot);
        slot
    }
}

// ---------------------------------------------------------------------------
// Tier 1.5: Flat open-addressed 128-bit inline hash table (24-byte entries)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct U128Entry {
    lo: u64,
    hi: u64,
    slot: u32,
    _pad: u32,
}

struct FlatU128Table {
    entries: Vec<U128Entry>,
    mask: usize,
    distinct: Vec<(u64, u64)>,
}

impl FlatU128Table {
    fn new() -> Self {
        FlatU128Table {
            entries: vec![U128Entry { lo: 0, hi: 0, slot: EMPTY, _pad: 0 }; INITIAL_CAP],
            mask: INITIAL_CAP - 1,
            distinct: Vec::new(),
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.distinct.len()
    }

    fn bytes(&self) -> u64 {
        (self.entries.capacity() * size_of::<U128Entry>() + self.distinct.capacity() * size_of::<(u64, u64)>()) as u64
    }

    #[inline(always)]
    fn get_or_insert(&mut self, lo: u64, hi: u64) -> u32 {
        let mut idx = hash_u128(lo, hi) & self.mask;
        loop {
            let e = self.entries[idx];
            if e.lo == lo && e.hi == hi && e.slot != EMPTY {
                return e.slot;
            }
            if e.slot == EMPTY {
                return self.insert_at(idx, lo, hi);
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[cold]
    #[inline(never)]
    fn insert_at(&mut self, idx: usize, lo: u64, hi: u64) -> u32 {
        let slot = self.distinct.len() as u32;
        if should_grow(self.distinct.len() + 1, self.entries.len()) {
            self.grow();
            let mut i = hash_u128(lo, hi) & self.mask;
            while self.entries[i].slot != EMPTY {
                i = (i + 1) & self.mask;
            }
            self.entries[i] = U128Entry { lo, hi, slot, _pad: 0 };
        } else {
            self.entries[idx] = U128Entry { lo, hi, slot, _pad: 0 };
        }
        self.distinct.push((lo, hi));
        slot
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self) {
        let new_cap = (self.entries.len() * 2).max(INITIAL_CAP);
        let new_mask = new_cap - 1;
        let mut next = vec![U128Entry { lo: 0, hi: 0, slot: EMPTY, _pad: 0 }; new_cap];
        for e in &self.entries {
            if e.slot != EMPTY {
                let mut i = hash_u128(e.lo, e.hi) & new_mask;
                while next[i].slot != EMPTY {
                    i = (i + 1) & new_mask;
                }
                next[i] = *e;
            }
        }
        self.entries = next;
        self.mask = new_mask;
    }
}

// ---------------------------------------------------------------------------
// Tier 2: Flat arena-backed open-addressed byte-key hash table
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct BytesEntry {
    hash: u64,
    slot: u32,
    /// Byte offset into `arena` where `[len: u32 NE][key bytes...]` starts.
    off: u32,
}

struct FlatBytesTable {
    entries: Vec<BytesEntry>,
    mask: usize,
    arena: Vec<u8>,
    count: usize,
}

impl FlatBytesTable {
    fn new() -> Self {
        FlatBytesTable {
            entries: vec![BytesEntry { hash: 0, slot: EMPTY, off: 0 }; INITIAL_CAP],
            mask: INITIAL_CAP - 1,
            arena: Vec::new(),
            count: 0,
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.count
    }

    fn bytes(&self) -> u64 {
        (self.entries.capacity() * size_of::<BytesEntry>() + self.arena.capacity()) as u64
    }

    #[inline(always)]
    fn arena_eq(&self, off: u32, key: &[u8]) -> bool {
        let off = off as usize;
        let len = u32::from_ne_bytes(self.arena[off..off + 4].try_into().unwrap()) as usize;
        len == key.len() && &self.arena[off + 4..off + 4 + len] == key
    }

    /// Returns `(slot, is_new)`.
    #[inline(always)]
    fn get_or_insert(&mut self, key: &[u8]) -> Result<(u32, bool)> {
        let h = hash_bytes(key);
        let mut idx = (h as usize) & self.mask;
        loop {
            let e = self.entries[idx];
            if e.slot == EMPTY {
                return self.insert_at(idx, h, key);
            }
            if e.hash == h && self.arena_eq(e.off, key) {
                return Ok((e.slot, false));
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[cold]
    #[inline(never)]
    fn insert_at(&mut self, idx: usize, h: u64, key: &[u8]) -> Result<(u32, bool)> {
        let off: u32 =
            self.arena.len().try_into().map_err(|_| Error::data("hash group_by distinct key bytes exceed 4 GiB"))?;
        let key_len: u32 = key.len().try_into().map_err(|_| Error::data("hash group_by key exceeds 4 GiB"))?;
        self.arena.extend_from_slice(&key_len.to_ne_bytes());
        self.arena.extend_from_slice(key);

        let slot = self.count as u32;
        self.count += 1;
        if should_grow(self.count, self.entries.len()) {
            self.grow();
            let mut i = (h as usize) & self.mask;
            while self.entries[i].slot != EMPTY {
                i = (i + 1) & self.mask;
            }
            self.entries[i] = BytesEntry { hash: h, slot, off };
        } else {
            self.entries[idx] = BytesEntry { hash: h, slot, off };
        }
        Ok((slot, true))
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self) {
        let new_cap = (self.entries.len() * 2).max(INITIAL_CAP);
        let new_mask = new_cap - 1;
        let mut next = vec![BytesEntry { hash: 0, slot: EMPTY, off: 0 }; new_cap];
        for e in &self.entries {
            if e.slot != EMPTY {
                let mut i = (e.hash as usize) & new_mask;
                while next[i].slot != EMPTY {
                    i = (i + 1) & new_mask;
                }
                next[i] = *e;
            }
        }
        self.entries = next;
        self.mask = new_mask;
    }
}

/// Per-column string dictionary interning `Utf8` / `LargeUtf8` values into `u32` IDs so composite keys containing
/// strings (such as `(hvfhs_license_num, PULocationID, DOLocationID)`) pack directly into [`FlatU64Table`] or
/// [`FlatU128Table`].
struct StringDict {
    table: FlatBytesTable,
    /// Offsets into `table.arena` for each assigned ID `0..table.len()`.
    id_offsets: Vec<u32>,
    large: bool,
}

impl StringDict {
    fn new(large: bool) -> Self {
        StringDict { table: FlatBytesTable::new(), id_offsets: Vec::new(), large }
    }

    fn bytes(&self) -> u64 {
        self.table.bytes() + (self.id_offsets.capacity() * size_of::<u32>()) as u64
    }

    #[inline(always)]
    fn intern(&mut self, bytes: &[u8]) -> Result<u32> {
        let arena_before = self.table.arena.len() as u32;
        let (id, is_new) = self.table.get_or_insert(bytes)?;
        if is_new {
            self.id_offsets.push(arena_before);
        }
        Ok(id)
    }

    #[inline(always)]
    fn get_bytes(&self, id: u32) -> &[u8] {
        let off = self.id_offsets[id as usize] as usize;
        let len = u32::from_ne_bytes(self.table.arena[off..off + 4].try_into().unwrap()) as usize;
        &self.table.arena[off + 4..off + 4 + len]
    }

    fn unpack(&self, ids: impl Iterator<Item = Option<u32>>, n: usize) -> ArrayRef {
        if self.large {
            let mut b = LargeStringBuilder::with_capacity(n, n * 8);
            for id in ids {
                match id {
                    Some(i) => b.append_value(std::str::from_utf8(self.get_bytes(i)).unwrap()),
                    None => b.append_null(),
                }
            }
            Arc::new(b.finish())
        } else {
            let mut b = StringBuilder::with_capacity(n, n * 8);
            for id in ids {
                match id {
                    Some(i) => b.append_value(std::str::from_utf8(self.get_bytes(i)).unwrap()),
                    None => b.append_null(),
                }
            }
            Arc::new(b.finish())
        }
    }
}

// ---------------------------------------------------------------------------
// Key packing plan (chosen once at HashFold construction)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct PackedField {
    part: HashKeyPart,
    data_type: DataType,
    /// Bit offset within the packed key (`0..64` for `PackedU64`, `0..128` for `PackedU128`).
    shift: u32,
    /// Exact bit width of this field (`1..=64`).
    bits: u32,
    /// Optional known `[low, low + len)` integer range from `KeyLayout::Range` (enables tight bit-packing).
    range: Option<(i64, u32)>,
    /// Index into `HashGroup`'s `dicts` when this field is a dictionary-interned `Utf8` / `LargeUtf8` column.
    dict_idx: Option<usize>,
}

struct PackedPlan {
    fields: Vec<PackedField>,
    dict_large: Vec<bool>,
    /// When `drop_nulls == false` and all fields + null bits fit in the word width, bit `null_bit_shift + i` is 1 iff
    /// field `i` is valid.
    null_bit_shift: Option<u32>,
    /// Single 64-bit key column with `drop_nulls == false`: NULL is stored in `FlatU64Table::null_slot`.
    single_nullable_u64: bool,
}

struct BytesPlan {
    /// Encoding order: fixed-width columns first, variable-length columns last (eliminates length prefix on the final
    /// string column).
    encode_order: Vec<usize>,
}

enum KeyPlan {
    PackedU64(PackedPlan),
    PackedU128(PackedPlan),
    Bytes(BytesPlan),
}

fn fixed_bits(dt: &DataType) -> Option<u32> {
    match dt {
        DataType::Boolean | DataType::Int8 | DataType::UInt8 => Some(8),
        DataType::Int16 | DataType::UInt16 => Some(16),
        DataType::Int32 | DataType::UInt32 | DataType::Float32 | DataType::Date32 => Some(32),
        DataType::Int64 | DataType::UInt64 | DataType::Float64 | DataType::Date64 | DataType::Timestamp(_, _) => {
            Some(64)
        }
        _ => None,
    }
}

fn range_bits(len: u32) -> u32 {
    if len <= 1 { 1 } else { 32 - (len - 1).leading_zeros() }
}

fn choose_key_plan(parts: &[HashKeyPart], ranges: &[Option<(i64, u32)>], drop_nulls: bool) -> KeyPlan {
    // Only dictionary-intern strings on composite keys (single-column Utf8 is already optimal in FlatBytesTable).
    let allow_dict = parts.len() > 1;
    let mut fields = Vec::with_capacity(parts.len());
    let mut dict_large = Vec::new();
    let mut shift = 0u32;
    let mut can_pack = !parts.is_empty();

    for (part, &range) in parts.iter().zip(ranges) {
        let is_direct = matches!(part, HashKeyPart::Cell { .. } | HashKeyPart::Extra { .. });
        let dt = part.data_type();
        if !is_direct {
            can_pack = false;
            break;
        }
        if let Some(full_bits) = fixed_bits(&dt) {
            let (bits, used_range) = match range {
                Some((low, len)) if len > 0 => {
                    let rb = range_bits(len);
                    if rb < full_bits { (rb, Some((low, len))) } else { (full_bits, None) }
                }
                _ => (full_bits, None),
            };
            // Keep each field within a single 64-bit half (lo or hi) so packing/unpacking never straddles 64.
            if shift < 64 && shift + bits > 64 {
                shift = 64;
            }
            if shift + bits <= 128 {
                fields.push(PackedField {
                    part: part.clone(),
                    data_type: dt,
                    shift,
                    bits,
                    range: used_range,
                    dict_idx: None,
                });
                shift += bits;
                continue;
            }
        } else if allow_dict && matches!(dt, DataType::Utf8 | DataType::LargeUtf8) {
            let bits = 32u32;
            if shift < 64 && shift + bits > 64 {
                shift = 64;
            }
            if shift + bits <= 128 {
                let dict_idx = dict_large.len();
                dict_large.push(matches!(dt, DataType::LargeUtf8));
                fields.push(PackedField {
                    part: part.clone(),
                    data_type: dt,
                    shift,
                    bits,
                    range: None,
                    dict_idx: Some(dict_idx),
                });
                shift += bits;
                continue;
            }
        }
        can_pack = false;
        break;
    }

    if can_pack {
        let n_fields = fields.len() as u32;
        if drop_nulls {
            if shift <= 64 {
                return KeyPlan::PackedU64(PackedPlan {
                    fields,
                    dict_large,
                    null_bit_shift: None,
                    single_nullable_u64: false,
                });
            }
            return KeyPlan::PackedU128(PackedPlan {
                fields,
                dict_large,
                null_bit_shift: None,
                single_nullable_u64: false,
            });
        }
        if fields.len() == 1 && shift == 64 && dict_large.is_empty() {
            return KeyPlan::PackedU64(PackedPlan {
                fields,
                dict_large,
                null_bit_shift: None,
                single_nullable_u64: true,
            });
        }
        if shift + n_fields <= 64 {
            return KeyPlan::PackedU64(PackedPlan {
                fields,
                dict_large,
                null_bit_shift: Some(shift),
                single_nullable_u64: false,
            });
        }
        // Place null bits in the upper half (never straddling 64).
        let nb_shift = if shift < 64 && shift + n_fields > 64 { 64 } else { shift };
        if nb_shift + n_fields <= 128 {
            return KeyPlan::PackedU128(PackedPlan {
                fields,
                dict_large,
                null_bit_shift: Some(nb_shift),
                single_nullable_u64: false,
            });
        }
    }

    let mut fixed = Vec::new();
    let mut variable = Vec::new();
    for (i, part) in parts.iter().enumerate() {
        if matches!(part.data_type(), DataType::Utf8 | DataType::LargeUtf8) {
            variable.push(i);
        } else {
            fixed.push(i);
        }
    }
    fixed.extend(variable);
    KeyPlan::Bytes(BytesPlan { encode_order: fixed })
}

// ---------------------------------------------------------------------------
// Hoisted per-strip / per-batch key column accessors (zero per-row downcast)
// ---------------------------------------------------------------------------

enum KeySlice<'a> {
    BoolVals(&'a [u8], Option<&'a [u8]>),
    ArrowBool(&'a BooleanArray, usize),
    I8(&'a [i8], Valid<'a>, usize),
    I16(&'a [i16], Valid<'a>, usize),
    I32(&'a [i32], Valid<'a>, usize),
    I64(&'a [i64], Valid<'a>, usize),
    U8(&'a [u8], Valid<'a>, usize),
    U16(&'a [u16], Valid<'a>, usize),
    U32(&'a [u32], Valid<'a>, usize),
    U64(&'a [u64], Valid<'a>, usize),
    F32(&'a [f32], Valid<'a>, usize),
    F64(&'a [f64], Valid<'a>, usize),
    Utf8 { offsets: &'a [i32], data: &'a [u8], nulls: Option<&'a NullBuffer>, base: usize },
    LargeUtf8 { offsets: &'a [i64], data: &'a [u8], nulls: Option<&'a NullBuffer>, base: usize },
    Axis { dimension: usize, values: &'a ArrayRef },
    Raster(&'a Labels),
}

#[derive(Clone, Copy)]
enum Valid<'a> {
    All,
    Bytes(&'a [u8]),
    Nulls(&'a NullBuffer),
}

impl Valid<'_> {
    #[inline(always)]
    fn is_valid(&self, idx: usize) -> bool {
        match self {
            Valid::All => true,
            Valid::Bytes(b) => b[idx] != 0,
            Valid::Nulls(n) => n.is_valid(idx),
        }
    }
}

fn slice_from_values<'a>(values: &'a Values<'_>, valid: Option<&'a [u8]>) -> KeySlice<'a> {
    let v = valid.map_or(Valid::All, Valid::Bytes);
    match values {
        Values::Bool(s) => KeySlice::BoolVals(s, valid),
        Values::Int8(s) => KeySlice::I8(s, v, 0),
        Values::Int16(s) => KeySlice::I16(s, v, 0),
        Values::Int32(s) => KeySlice::I32(s, v, 0),
        Values::Int64(s) => KeySlice::I64(s, v, 0),
        Values::UInt8(s) => KeySlice::U8(s, v, 0),
        Values::UInt16(s) => KeySlice::U16(s, v, 0),
        Values::UInt32(s) => KeySlice::U32(s, v, 0),
        Values::UInt64(s) => KeySlice::U64(s, v, 0),
        Values::Float32(s) => KeySlice::F32(s, v, 0),
        Values::Float64(s) => KeySlice::F64(s, v, 0),
    }
}

fn slice_from_array<'a>(array: &'a ArrayRef, base: usize) -> KeySlice<'a> {
    let v = array.nulls().map_or(Valid::All, Valid::Nulls);
    match array.data_type() {
        DataType::Boolean => KeySlice::ArrowBool(array.as_boolean(), base),
        DataType::Int8 => KeySlice::I8(array.as_primitive::<arrow::datatypes::Int8Type>().values(), v, base),
        DataType::Int16 => KeySlice::I16(array.as_primitive::<arrow::datatypes::Int16Type>().values(), v, base),
        DataType::Int32 => KeySlice::I32(array.as_primitive::<arrow::datatypes::Int32Type>().values(), v, base),
        DataType::Int64 => KeySlice::I64(array.as_primitive::<arrow::datatypes::Int64Type>().values(), v, base),
        DataType::UInt8 => KeySlice::U8(array.as_primitive::<arrow::datatypes::UInt8Type>().values(), v, base),
        DataType::UInt16 => KeySlice::U16(array.as_primitive::<arrow::datatypes::UInt16Type>().values(), v, base),
        DataType::UInt32 => KeySlice::U32(array.as_primitive::<arrow::datatypes::UInt32Type>().values(), v, base),
        DataType::UInt64 => KeySlice::U64(array.as_primitive::<arrow::datatypes::UInt64Type>().values(), v, base),
        DataType::Float32 => KeySlice::F32(array.as_primitive::<arrow::datatypes::Float32Type>().values(), v, base),
        DataType::Float64 => KeySlice::F64(array.as_primitive::<arrow::datatypes::Float64Type>().values(), v, base),
        DataType::Date32 => KeySlice::I32(array.as_primitive::<arrow::datatypes::Date32Type>().values(), v, base),
        DataType::Date64 => KeySlice::I64(array.as_primitive::<arrow::datatypes::Date64Type>().values(), v, base),
        DataType::Timestamp(unit, _) => {
            let vals: &'a [i64] = match unit {
                TimeUnit::Second => array.as_primitive::<arrow::datatypes::TimestampSecondType>().values(),
                TimeUnit::Millisecond => array.as_primitive::<arrow::datatypes::TimestampMillisecondType>().values(),
                TimeUnit::Microsecond => array.as_primitive::<arrow::datatypes::TimestampMicrosecondType>().values(),
                TimeUnit::Nanosecond => array.as_primitive::<arrow::datatypes::TimestampNanosecondType>().values(),
            };
            KeySlice::I64(vals, v, base)
        }
        DataType::Utf8 => {
            let arr = array.as_string::<i32>();
            KeySlice::Utf8 { offsets: arr.value_offsets(), data: arr.value_data(), nulls: arr.nulls(), base }
        }
        DataType::LargeUtf8 => {
            let arr = array.as_string::<i64>();
            KeySlice::LargeUtf8 { offsets: arr.value_offsets(), data: arr.value_data(), nulls: arr.nulls(), base }
        }
        other => unreachable!("unsupported key type {other}"),
    }
}

fn slice_from_strip<'a>(part: &'a HashKeyPart, strip: &'a Strip<'_>) -> KeySlice<'a> {
    match part {
        HashKeyPart::Cell { column, .. } => {
            let col = &strip.columns[*column];
            slice_from_values(&col.values, col.valid.as_deref())
        }
        HashKeyPart::Extra { index, .. } => slice_from_array(&strip.chunk.extra[*index], strip.cells.start),
        HashKeyPart::Axis { dimension, values } => KeySlice::Axis { dimension: *dimension, values },
        HashKeyPart::Raster(labels) => KeySlice::Raster(labels),
    }
}

// ---------------------------------------------------------------------------
// Columnar packing & unpacking for PackedU64 / PackedU128
// ---------------------------------------------------------------------------

struct PackTarget<'a> {
    /// Target 64-bit word slice (either `lo` or `hi` half).
    out: &'a mut [u64],
    /// Null-bit word slice (may be the same half as `out` or the upper half for `PackedU128`).
    null_out: Option<&'a mut [u64]>,
    kept: &'a mut [u8],
    all_kept: &'a mut bool,
    single_null_mask: Option<&'a mut [u8]>,
}

/// Packs one key column (fixed-width, range-bounded integer, or dict-interned string) into `target.out` at `shift`
/// (`0..64`).
fn pack_field_into_word(
    slice: &KeySlice<'_>,
    field: &PackedField,
    drop_nulls: bool,
    null_bit: Option<u32>,
    dict: Option<&mut StringDict>,
    target: PackTarget<'_>,
) -> Result<()> {
    let PackTarget { out, mut null_out, kept, all_kept, single_null_mask } = target;
    let len = out.len();
    let shift = field.shift & 63;
    let valid_flag = null_bit.map_or(0u64, |b| 1u64 << (b & 63));
    let same_null_word = null_out.is_none();

    if let Some((low, range_len)) = field.range {
        let range_limit = range_len as u64;
        macro_rules! pack_range {
            ($vals:expr, $valid:expr, $base:expr) => {{
                let vals = $vals;
                let base = $base;
                let mut oob = false;
                match $valid {
                    Valid::All if *all_kept && valid_flag == 0 => {
                        for (dst, &val) in out.iter_mut().zip(&vals[base..base + len]) {
                            let above = (val as i64).wrapping_sub(low) as u64;
                            oob |= above >= range_limit;
                            *dst |= above << shift;
                        }
                    }
                    Valid::All => {
                        for row in 0..len {
                            if kept[row] != 0 {
                                let above = (vals[base + row] as i64).wrapping_sub(low) as u64;
                                oob |= above >= range_limit;
                                out[row] |= above << shift;
                                if valid_flag != 0 {
                                    if same_null_word {
                                        out[row] |= valid_flag;
                                    } else if let Some(no) = null_out.as_deref_mut() {
                                        no[row] |= valid_flag;
                                    }
                                }
                            }
                        }
                    }
                    valid => {
                        for row in 0..len {
                            if kept[row] == 0 {
                                continue;
                            }
                            let idx = base + row;
                            if valid.is_valid(idx) {
                                let above = (vals[idx] as i64).wrapping_sub(low) as u64;
                                oob |= above >= range_limit;
                                out[row] |= above << shift;
                                if valid_flag != 0 {
                                    if same_null_word {
                                        out[row] |= valid_flag;
                                    } else if let Some(no) = null_out.as_deref_mut() {
                                        no[row] |= valid_flag;
                                    }
                                }
                            } else if drop_nulls {
                                kept[row] = 0;
                                *all_kept = false;
                            }
                        }
                    }
                }
                if oob {
                    return Err(Error::data("a key value is outside its expected range"));
                }
            }};
        }

        match *slice {
            KeySlice::I8(vals, v, base) => pack_range!(vals, v, base),
            KeySlice::U8(vals, v, base) => pack_range!(vals, v, base),
            KeySlice::I16(vals, v, base) => pack_range!(vals, v, base),
            KeySlice::U16(vals, v, base) => pack_range!(vals, v, base),
            KeySlice::I32(vals, v, base) => pack_range!(vals, v, base),
            KeySlice::U32(vals, v, base) => pack_range!(vals, v, base),
            KeySlice::I64(vals, v, base) => pack_range!(vals, v, base),
            KeySlice::U64(vals, v, base) => pack_range!(vals, v, base),
            _ => unreachable!("non-integer key with range"),
        }
        return Ok(());
    }

    if let Some(dict) = dict {
        macro_rules! pack_str {
            ($offsets:expr, $data:expr, $nulls:expr, $base:expr) => {{
                let offsets = $offsets;
                let data = $data;
                let base = $base;
                let mut prev: Option<(&[u8], u32)> = None;
                match $nulls {
                    None if *all_kept && valid_flag == 0 => {
                        for (row, dst) in out.iter_mut().enumerate() {
                            let idx = base + row;
                            let s = &data[offsets[idx] as usize..offsets[idx + 1] as usize];
                            let id = if let Some((ps, pid)) = prev
                                && ps == s
                            {
                                pid
                            } else {
                                let id = dict.intern(s)?;
                                prev = Some((s, id));
                                id
                            };
                            *dst |= (id as u64) << shift;
                        }
                    }
                    None => {
                        for row in 0..len {
                            if kept[row] == 0 {
                                continue;
                            }
                            let idx = base + row;
                            let s = &data[offsets[idx] as usize..offsets[idx + 1] as usize];
                            let id = if let Some((ps, pid)) = prev
                                && ps == s
                            {
                                pid
                            } else {
                                let id = dict.intern(s)?;
                                prev = Some((s, id));
                                id
                            };
                            out[row] |= (id as u64) << shift;
                            if valid_flag != 0 {
                                if same_null_word {
                                    out[row] |= valid_flag;
                                } else if let Some(no) = null_out.as_deref_mut() {
                                    no[row] |= valid_flag;
                                }
                            }
                        }
                    }
                    Some(nulls) => {
                        for row in 0..len {
                            if kept[row] == 0 {
                                continue;
                            }
                            let idx = base + row;
                            if nulls.is_valid(idx) {
                                let s = &data[offsets[idx] as usize..offsets[idx + 1] as usize];
                                let id = if let Some((ps, pid)) = prev
                                    && ps == s
                                {
                                    pid
                                } else {
                                    let id = dict.intern(s)?;
                                    prev = Some((s, id));
                                    id
                                };
                                out[row] |= (id as u64) << shift;
                                if valid_flag != 0 {
                                    if same_null_word {
                                        out[row] |= valid_flag;
                                    } else if let Some(no) = null_out.as_deref_mut() {
                                        no[row] |= valid_flag;
                                    }
                                }
                            } else if drop_nulls {
                                kept[row] = 0;
                                *all_kept = false;
                            }
                        }
                    }
                }
            }};
        }

        match *slice {
            KeySlice::Utf8 { offsets, data, nulls, base } => pack_str!(offsets, data, nulls, base),
            KeySlice::LargeUtf8 { offsets, data, nulls, base } => pack_str!(offsets, data, nulls, base),
            _ => unreachable!("non-string slice with StringDict"),
        }
        return Ok(());
    }

    macro_rules! pack_slice {
        ($vals:expr, $valid:expr, $base:expr, $to_u64:expr) => {{
            let vals = $vals;
            let base = $base;
            let to_u64 = $to_u64;
            match ($valid, single_null_mask) {
                (Valid::All, Some(nmask)) => {
                    nmask[..len].fill(0);
                    for (row, dst) in out.iter_mut().enumerate() {
                        *dst |= to_u64(vals[base + row]) << shift;
                        if valid_flag != 0 {
                            if same_null_word {
                                *dst |= valid_flag;
                            } else if let Some(no) = null_out.as_deref_mut() {
                                no[row] |= valid_flag;
                            }
                        }
                    }
                }
                (Valid::All, None) => {
                    for (row, dst) in out.iter_mut().enumerate() {
                        *dst |= to_u64(vals[base + row]) << shift;
                        if valid_flag != 0 {
                            if same_null_word {
                                *dst |= valid_flag;
                            } else if let Some(no) = null_out.as_deref_mut() {
                                no[row] |= valid_flag;
                            }
                        }
                    }
                }
                (valid, Some(nmask)) => {
                    for row in 0..len {
                        let idx = base + row;
                        if valid.is_valid(idx) {
                            nmask[row] = 0;
                            out[row] |= to_u64(vals[idx]) << shift;
                        } else {
                            nmask[row] = 1;
                        }
                    }
                }
                (valid, None) => {
                    for row in 0..len {
                        let idx = base + row;
                        if valid.is_valid(idx) {
                            out[row] |= to_u64(vals[idx]) << shift;
                            if valid_flag != 0 {
                                if same_null_word {
                                    out[row] |= valid_flag;
                                } else if let Some(no) = null_out.as_deref_mut() {
                                    no[row] |= valid_flag;
                                }
                            }
                        } else if drop_nulls {
                            kept[row] = 0;
                            *all_kept = false;
                        }
                    }
                }
            }
        }};
    }

    match *slice {
        KeySlice::BoolVals(vals, valid) => {
            let v = valid.map_or(Valid::All, Valid::Bytes);
            pack_slice!(vals, v, 0, |x: u8| (x != 0) as u64);
        }
        KeySlice::ArrowBool(arr, base) => match (arr.nulls(), single_null_mask) {
            (None, Some(nmask)) => {
                nmask[..len].fill(0);
                for (row, dst) in out.iter_mut().enumerate() {
                    *dst |= (arr.value(base + row) as u64) << shift;
                    if valid_flag != 0 {
                        if same_null_word {
                            *dst |= valid_flag;
                        } else if let Some(no) = null_out.as_deref_mut() {
                            no[row] |= valid_flag;
                        }
                    }
                }
            }
            (None, None) => {
                for (row, dst) in out.iter_mut().enumerate() {
                    *dst |= (arr.value(base + row) as u64) << shift;
                    if valid_flag != 0 {
                        if same_null_word {
                            *dst |= valid_flag;
                        } else if let Some(no) = null_out.as_deref_mut() {
                            no[row] |= valid_flag;
                        }
                    }
                }
            }
            (Some(nulls), Some(nmask)) => {
                for row in 0..len {
                    let idx = base + row;
                    if nulls.is_valid(idx) {
                        nmask[row] = 0;
                        out[row] |= (arr.value(idx) as u64) << shift;
                    } else {
                        nmask[row] = 1;
                    }
                }
            }
            (Some(nulls), None) => {
                for row in 0..len {
                    let idx = base + row;
                    if nulls.is_valid(idx) {
                        out[row] |= (arr.value(idx) as u64) << shift;
                        if valid_flag != 0 {
                            if same_null_word {
                                out[row] |= valid_flag;
                            } else if let Some(no) = null_out.as_deref_mut() {
                                no[row] |= valid_flag;
                            }
                        }
                    } else if drop_nulls {
                        kept[row] = 0;
                        *all_kept = false;
                    }
                }
            }
        },
        KeySlice::I8(vals, valid, base) => pack_slice!(vals, valid, base, |x: i8| x as u8 as u64),
        KeySlice::U8(vals, valid, base) => pack_slice!(vals, valid, base, |x: u8| x as u64),
        KeySlice::I16(vals, valid, base) => pack_slice!(vals, valid, base, |x: i16| x as u16 as u64),
        KeySlice::U16(vals, valid, base) => pack_slice!(vals, valid, base, |x: u16| x as u64),
        KeySlice::I32(vals, valid, base) => pack_slice!(vals, valid, base, |x: i32| x as u32 as u64),
        KeySlice::U32(vals, valid, base) => pack_slice!(vals, valid, base, |x: u32| x as u64),
        KeySlice::I64(vals, valid, base) => pack_slice!(vals, valid, base, |x: i64| x as u64),
        KeySlice::U64(vals, valid, base) => pack_slice!(vals, valid, base, |x: u64| x),
        KeySlice::F32(vals, valid, base) => pack_slice!(vals, valid, base, |x: f32| canon_f32(x) as u64),
        KeySlice::F64(vals, valid, base) => pack_slice!(vals, valid, base, canon_f64),
        _ => unreachable!("non-fixed key in pack_field_into_word"),
    }
    Ok(())
}

/// Unpacks a `PackedPlan`'s distinct keys into typed Arrow arrays at `close()`.
fn unpack_packed_keys(
    plan: &PackedPlan,
    dicts: &[StringDict],
    n: usize,
    null_slot: Option<u32>,
    get_word: impl Fn(usize, bool) -> u64,
) -> Vec<ArrayRef> {
    let mut arrays = Vec::with_capacity(plan.fields.len());

    for (i, field) in plan.fields.iter().enumerate() {
        let hi = field.shift >= 64;
        let shift = field.shift & 63;
        let mask = if field.bits == 64 { u64::MAX } else { (1u64 << field.bits) - 1 };

        let nulls = if plan.single_nullable_u64 {
            null_slot.map(|ns| NullBuffer::new(BooleanBuffer::collect_bool(n, |row| row != ns as usize)))
        } else if let Some(nb) = plan.null_bit_shift {
            let nb_hi = nb >= 64;
            let bit = 1u64 << ((nb + i as u32) & 63);
            let any_null = (0..n).any(|row| (get_word(row, nb_hi) & bit) == 0);
            any_null.then(|| NullBuffer::new(BooleanBuffer::collect_bool(n, |row| (get_word(row, nb_hi) & bit) != 0)))
        } else {
            None
        };

        if let Some(dict_idx) = field.dict_idx {
            let dict = &dicts[dict_idx];
            let ids = (0..n).map(|row| {
                if nulls.as_ref().is_some_and(|nb| nb.is_null(row)) {
                    None
                } else {
                    Some(((get_word(row, hi) >> shift) & mask) as u32)
                }
            });
            arrays.push(dict.unpack(ids, n));
            continue;
        }

        let extract = |row: usize| -> u64 { (get_word(row, hi) >> shift) & mask };

        let arr: ArrayRef = if let Some((low, _)) = field.range {
            match &field.data_type {
                DataType::Int8 => {
                    let vals: Vec<i8> = (0..n).map(|r| (low + extract(r) as i64) as i8).collect();
                    Arc::new(Int8Array::new(vals.into(), nulls))
                }
                DataType::UInt8 => {
                    let vals: Vec<u8> = (0..n).map(|r| (low + extract(r) as i64) as u8).collect();
                    Arc::new(UInt8Array::new(vals.into(), nulls))
                }
                DataType::Int16 => {
                    let vals: Vec<i16> = (0..n).map(|r| (low + extract(r) as i64) as i16).collect();
                    Arc::new(Int16Array::new(vals.into(), nulls))
                }
                DataType::UInt16 => {
                    let vals: Vec<u16> = (0..n).map(|r| (low + extract(r) as i64) as u16).collect();
                    Arc::new(UInt16Array::new(vals.into(), nulls))
                }
                DataType::Int32 => {
                    let vals: Vec<i32> = (0..n).map(|r| (low + extract(r) as i64) as i32).collect();
                    Arc::new(Int32Array::new(vals.into(), nulls))
                }
                DataType::UInt32 => {
                    let vals: Vec<u32> = (0..n).map(|r| (low + extract(r) as i64) as u32).collect();
                    Arc::new(UInt32Array::new(vals.into(), nulls))
                }
                DataType::Int64 => {
                    let vals: Vec<i64> = (0..n).map(|r| low + extract(r) as i64).collect();
                    Arc::new(Int64Array::new(vals.into(), nulls))
                }
                DataType::UInt64 => {
                    let vals: Vec<u64> = (0..n).map(|r| (low as u64).wrapping_add(extract(r))).collect();
                    Arc::new(UInt64Array::new(vals.into(), nulls))
                }
                other => unreachable!("non-integer range type {other}"),
            }
        } else {
            match &field.data_type {
                DataType::Boolean => {
                    let vals = BooleanBuffer::collect_bool(n, |r| (extract(r) & 1) != 0);
                    Arc::new(BooleanArray::new(vals, nulls))
                }
                DataType::Int8 => {
                    let vals: Vec<i8> = (0..n).map(|r| extract(r) as u8 as i8).collect();
                    Arc::new(Int8Array::new(vals.into(), nulls))
                }
                DataType::UInt8 => {
                    let vals: Vec<u8> = (0..n).map(|r| extract(r) as u8).collect();
                    Arc::new(UInt8Array::new(vals.into(), nulls))
                }
                DataType::Int16 => {
                    let vals: Vec<i16> = (0..n).map(|r| extract(r) as u16 as i16).collect();
                    Arc::new(Int16Array::new(vals.into(), nulls))
                }
                DataType::UInt16 => {
                    let vals: Vec<u16> = (0..n).map(|r| extract(r) as u16).collect();
                    Arc::new(UInt16Array::new(vals.into(), nulls))
                }
                DataType::Int32 => {
                    let vals: Vec<i32> = (0..n).map(|r| extract(r) as u32 as i32).collect();
                    Arc::new(Int32Array::new(vals.into(), nulls))
                }
                DataType::UInt32 => {
                    let vals: Vec<u32> = (0..n).map(|r| extract(r) as u32).collect();
                    Arc::new(UInt32Array::new(vals.into(), nulls))
                }
                DataType::Int64 => {
                    let vals: Vec<i64> = (0..n).map(|r| extract(r) as i64).collect();
                    Arc::new(Int64Array::new(vals.into(), nulls))
                }
                DataType::UInt64 => {
                    let vals: Vec<u64> = (0..n).map(extract).collect();
                    Arc::new(UInt64Array::new(vals.into(), nulls))
                }
                DataType::Float32 => {
                    let vals: Vec<f32> = (0..n).map(|r| f32::from_bits(extract(r) as u32)).collect();
                    Arc::new(Float32Array::new(vals.into(), nulls))
                }
                DataType::Float64 => {
                    let vals: Vec<f64> = (0..n).map(|r| f64::from_bits(extract(r))).collect();
                    Arc::new(Float64Array::new(vals.into(), nulls))
                }
                DataType::Date32 => {
                    let vals: Vec<i32> = (0..n).map(|r| extract(r) as u32 as i32).collect();
                    Arc::new(Date32Array::new(vals.into(), nulls))
                }
                DataType::Date64 => {
                    let vals: Vec<i64> = (0..n).map(|r| extract(r) as i64).collect();
                    Arc::new(Date64Array::new(vals.into(), nulls))
                }
                DataType::Timestamp(unit, tz) => {
                    let vals: Vec<i64> = (0..n).map(|r| extract(r) as i64).collect();
                    match unit {
                        TimeUnit::Second => {
                            Arc::new(TimestampSecondArray::new(vals.into(), nulls).with_timezone_opt(tz.clone()))
                        }
                        TimeUnit::Millisecond => {
                            Arc::new(TimestampMillisecondArray::new(vals.into(), nulls).with_timezone_opt(tz.clone()))
                        }
                        TimeUnit::Microsecond => {
                            Arc::new(TimestampMicrosecondArray::new(vals.into(), nulls).with_timezone_opt(tz.clone()))
                        }
                        TimeUnit::Nanosecond => {
                            Arc::new(TimestampNanosecondArray::new(vals.into(), nulls).with_timezone_opt(tz.clone()))
                        }
                    }
                }
                other => unreachable!("non-fixed type {other} in unpack_packed_keys"),
            }
        };
        arrays.push(arr);
    }
    arrays
}

// ---------------------------------------------------------------------------
// Tier 2 key builders and fast slice encoder
// ---------------------------------------------------------------------------

enum KeyBuilder {
    Values { values: Values<'static>, valid: Option<Vec<u8>> },
    Date32 { values: Vec<i32>, valid: Option<Vec<u8>> },
    Date64 { values: Vec<i64>, valid: Option<Vec<u8>> },
    Timestamp { unit: TimeUnit, tz: Option<Arc<str>>, values: Vec<i64>, valid: Option<Vec<u8>> },
    Utf8(StringBuilder),
    LargeUtf8(LargeStringBuilder),
}

impl KeyBuilder {
    fn new(dt: &DataType) -> Self {
        if let Some(vt) = ValueType::from_arrow(dt) {
            return KeyBuilder::Values { values: Values::with_capacity(vt, 0), valid: None };
        }
        match dt {
            DataType::Date32 => KeyBuilder::Date32 { values: Vec::new(), valid: None },
            DataType::Date64 => KeyBuilder::Date64 { values: Vec::new(), valid: None },
            DataType::Timestamp(unit, tz) => {
                KeyBuilder::Timestamp { unit: *unit, tz: tz.clone(), values: Vec::new(), valid: None }
            }
            DataType::Utf8 => KeyBuilder::Utf8(StringBuilder::new()),
            DataType::LargeUtf8 => KeyBuilder::LargeUtf8(LargeStringBuilder::new()),
            other => unreachable!("unsupported key type {other} should be caught in check_supported_key_type"),
        }
    }

    fn len(&self) -> usize {
        match self {
            KeyBuilder::Values { values, .. } => values.len(),
            KeyBuilder::Date32 { values, .. } => values.len(),
            KeyBuilder::Date64 { values, .. } => values.len(),
            KeyBuilder::Timestamp { values, .. } => values.len(),
            KeyBuilder::Utf8(b) => arrow::array::ArrayBuilder::len(b),
            KeyBuilder::LargeUtf8(b) => arrow::array::ArrayBuilder::len(b),
        }
    }

    fn bytes(&self) -> u64 {
        match self {
            KeyBuilder::Values { values, valid } => values.bytes() + valid.as_ref().map_or(0, |v| v.len() as u64),
            KeyBuilder::Date32 { values, valid } => {
                (values.len() * 4) as u64 + valid.as_ref().map_or(0, |v| v.len() as u64)
            }
            KeyBuilder::Date64 { values, valid } | KeyBuilder::Timestamp { values, valid, .. } => {
                (values.len() * 8) as u64 + valid.as_ref().map_or(0, |v| v.len() as u64)
            }
            KeyBuilder::Utf8(b) => (b.values_slice().len() + b.offsets_slice().len() * 4) as u64,
            KeyBuilder::LargeUtf8(b) => (b.values_slice().len() + b.offsets_slice().len() * 8) as u64,
        }
    }

    fn push_null(&mut self) {
        let len = self.len();
        match self {
            KeyBuilder::Values { values, valid } => {
                let mask = valid.get_or_insert_with(|| vec![1; len]);
                mask.push(0);
                push_zero_value(values);
            }
            KeyBuilder::Date32 { values, valid } => {
                let mask = valid.get_or_insert_with(|| vec![1; len]);
                mask.push(0);
                values.push(0);
            }
            KeyBuilder::Date64 { values, valid } | KeyBuilder::Timestamp { values, valid, .. } => {
                let mask = valid.get_or_insert_with(|| vec![1; len]);
                mask.push(0);
                values.push(0);
            }
            KeyBuilder::Utf8(b) => b.append_null(),
            KeyBuilder::LargeUtf8(b) => b.append_null(),
        }
    }

    fn push_from_slice(&mut self, slice: &KeySlice<'_>, row: usize, strip: Option<(&Strip<'_>, &[u64])>) {
        match slice {
            KeySlice::BoolVals(vals, valid) => {
                if valid.is_some_and(|v| v[row] == 0) {
                    return self.push_null();
                }
                let KeyBuilder::Values { values: Values::Bool(v), valid } = self else { unreachable!() };
                if let Some(m) = valid {
                    m.push(1);
                }
                v.to_mut().push((vals[row] != 0) as u8);
            }
            KeySlice::ArrowBool(arr, base) => {
                let idx = base + row;
                if arr.is_null(idx) {
                    return self.push_null();
                }
                let KeyBuilder::Values { values: Values::Bool(v), valid } = self else { unreachable!() };
                if let Some(m) = valid {
                    m.push(1);
                }
                v.to_mut().push(arr.value(idx) as u8);
            }
            KeySlice::I8(vals, v, base) => {
                let idx = base + row;
                if !v.is_valid(idx) {
                    return self.push_null();
                }
                let KeyBuilder::Values { values: Values::Int8(dst), valid } = self else { unreachable!() };
                if let Some(m) = valid {
                    m.push(1);
                }
                dst.to_mut().push(vals[idx]);
            }
            KeySlice::I16(vals, v, base) => {
                let idx = base + row;
                if !v.is_valid(idx) {
                    return self.push_null();
                }
                let KeyBuilder::Values { values: Values::Int16(dst), valid } = self else { unreachable!() };
                if let Some(m) = valid {
                    m.push(1);
                }
                dst.to_mut().push(vals[idx]);
            }
            KeySlice::I32(vals, v, base) => {
                let idx = base + row;
                if !v.is_valid(idx) {
                    return self.push_null();
                }
                match self {
                    KeyBuilder::Values { values: Values::Int32(dst), valid } => {
                        if let Some(m) = valid {
                            m.push(1);
                        }
                        dst.to_mut().push(vals[idx]);
                    }
                    KeyBuilder::Date32 { values: dst, valid } => {
                        if let Some(m) = valid {
                            m.push(1);
                        }
                        dst.push(vals[idx]);
                    }
                    _ => unreachable!(),
                }
            }
            KeySlice::I64(vals, v, base) => {
                let idx = base + row;
                if !v.is_valid(idx) {
                    return self.push_null();
                }
                match self {
                    KeyBuilder::Values { values: Values::Int64(dst), valid } => {
                        if let Some(m) = valid {
                            m.push(1);
                        }
                        dst.to_mut().push(vals[idx]);
                    }
                    KeyBuilder::Date64 { values: dst, valid } | KeyBuilder::Timestamp { values: dst, valid, .. } => {
                        if let Some(m) = valid {
                            m.push(1);
                        }
                        dst.push(vals[idx]);
                    }
                    _ => unreachable!(),
                }
            }
            KeySlice::U8(vals, v, base) => {
                let idx = base + row;
                if !v.is_valid(idx) {
                    return self.push_null();
                }
                let KeyBuilder::Values { values: Values::UInt8(dst), valid } = self else { unreachable!() };
                if let Some(m) = valid {
                    m.push(1);
                }
                dst.to_mut().push(vals[idx]);
            }
            KeySlice::U16(vals, v, base) => {
                let idx = base + row;
                if !v.is_valid(idx) {
                    return self.push_null();
                }
                let KeyBuilder::Values { values: Values::UInt16(dst), valid } = self else { unreachable!() };
                if let Some(m) = valid {
                    m.push(1);
                }
                dst.to_mut().push(vals[idx]);
            }
            KeySlice::U32(vals, v, base) => {
                let idx = base + row;
                if !v.is_valid(idx) {
                    return self.push_null();
                }
                let KeyBuilder::Values { values: Values::UInt32(dst), valid } = self else { unreachable!() };
                if let Some(m) = valid {
                    m.push(1);
                }
                dst.to_mut().push(vals[idx]);
            }
            KeySlice::U64(vals, v, base) => {
                let idx = base + row;
                if !v.is_valid(idx) {
                    return self.push_null();
                }
                let KeyBuilder::Values { values: Values::UInt64(dst), valid } = self else { unreachable!() };
                if let Some(m) = valid {
                    m.push(1);
                }
                dst.to_mut().push(vals[idx]);
            }
            KeySlice::F32(vals, v, base) => {
                let idx = base + row;
                if !v.is_valid(idx) {
                    return self.push_null();
                }
                let KeyBuilder::Values { values: Values::Float32(dst), valid } = self else { unreachable!() };
                if let Some(m) = valid {
                    m.push(1);
                }
                dst.to_mut().push(vals[idx]);
            }
            KeySlice::F64(vals, v, base) => {
                let idx = base + row;
                if !v.is_valid(idx) {
                    return self.push_null();
                }
                let KeyBuilder::Values { values: Values::Float64(dst), valid } = self else { unreachable!() };
                if let Some(m) = valid {
                    m.push(1);
                }
                dst.to_mut().push(vals[idx]);
            }
            KeySlice::Utf8 { offsets, data, nulls, base } => {
                let idx = base + row;
                if nulls.is_some_and(|n| n.is_null(idx)) {
                    return self.push_null();
                }
                let KeyBuilder::Utf8(b) = self else { unreachable!() };
                let s = std::str::from_utf8(&data[offsets[idx] as usize..offsets[idx + 1] as usize]).unwrap();
                b.append_value(s);
            }
            KeySlice::LargeUtf8 { offsets, data, nulls, base } => {
                let idx = base + row;
                if nulls.is_some_and(|n| n.is_null(idx)) {
                    return self.push_null();
                }
                let KeyBuilder::LargeUtf8(b) = self else { unreachable!() };
                let s = std::str::from_utf8(&data[offsets[idx] as usize..offsets[idx + 1] as usize]).unwrap();
                b.append_value(s);
            }
            KeySlice::Axis { dimension, values } => {
                let (strip, origin) = strip.expect("axis key requires strip");
                let chunk_cell = strip.cells.start + row;
                let p = strip.chunk.shape.place(chunk_cell).plus(&strip.chunk.offset);
                let coord = (origin[*dimension] + p[*dimension] as u64) as usize;
                self.push_from_array(values, coord);
            }
            KeySlice::Raster(labels) => {
                let (strip, origin) = strip.expect("raster key requires strip");
                let dims = strip.chunk.shape.len();
                let chunk_cell = strip.cells.start + row;
                let p = strip.chunk.shape.place(chunk_cell).plus(&strip.chunk.offset);
                let r = (origin[dims - 2] + p[dims - 2] as u64) as usize;
                let c = (origin[dims - 1] + p[dims - 1] as u64) as usize;
                let g = labels.runs(r, c..c + 1).next().map(|(_, _, g)| g).unwrap_or(KeyLayout::MISSING);
                if g == KeyLayout::MISSING {
                    self.push_null();
                } else {
                    self.push_from_array(&labels.values, g as usize);
                }
            }
        }
    }

    fn push_from_array(&mut self, array: &ArrayRef, row: usize) {
        let slice = slice_from_array(array, 0);
        self.push_from_slice(&slice, row, None);
    }

    fn finish(self) -> ArrayRef {
        let to_nulls = |valid: Option<Vec<u8>>| {
            valid.map(|v| NullBuffer::new(BooleanBuffer::collect_bool(v.len(), |i| v[i] != 0)))
        };
        match self {
            KeyBuilder::Values { values, valid } => values.into_arrow(valid.as_deref()),
            KeyBuilder::Date32 { values, valid } => Arc::new(Date32Array::new(values.into(), to_nulls(valid))),
            KeyBuilder::Date64 { values, valid } => Arc::new(Date64Array::new(values.into(), to_nulls(valid))),
            KeyBuilder::Timestamp { unit, tz, values, valid } => {
                let nulls = to_nulls(valid);
                match unit {
                    TimeUnit::Second => Arc::new(TimestampSecondArray::new(values.into(), nulls).with_timezone_opt(tz)),
                    TimeUnit::Millisecond => {
                        Arc::new(TimestampMillisecondArray::new(values.into(), nulls).with_timezone_opt(tz))
                    }
                    TimeUnit::Microsecond => {
                        Arc::new(TimestampMicrosecondArray::new(values.into(), nulls).with_timezone_opt(tz))
                    }
                    TimeUnit::Nanosecond => {
                        Arc::new(TimestampNanosecondArray::new(values.into(), nulls).with_timezone_opt(tz))
                    }
                }
            }
            KeyBuilder::Utf8(mut b) => Arc::new(b.finish()),
            KeyBuilder::LargeUtf8(mut b) => Arc::new(b.finish()),
        }
    }
}

/// Encodes one hoisted `KeySlice` element at `row` into `buf` (returns `false` if null and `drop_nulls` is true).
#[inline(always)]
fn encode_slice(
    slice: &KeySlice<'_>,
    row: usize,
    drop_nulls: bool,
    is_last: bool,
    strip: Option<(&Strip<'_>, &[u64])>,
    buf: &mut Vec<u8>,
) -> bool {
    macro_rules! check_null {
        ($is_valid:expr) => {
            if !$is_valid {
                if drop_nulls {
                    return false;
                }
                buf.push(0);
                return true;
            }
            if !drop_nulls {
                buf.push(1);
            }
        };
    }

    match *slice {
        KeySlice::BoolVals(vals, valid) => {
            check_null!(valid.is_none_or(|v| v[row] != 0));
            buf.push((vals[row] != 0) as u8);
        }
        KeySlice::ArrowBool(arr, base) => {
            let idx = base + row;
            check_null!(!arr.is_null(idx));
            buf.push(arr.value(idx) as u8);
        }
        KeySlice::I8(vals, v, base) => {
            let idx = base + row;
            check_null!(v.is_valid(idx));
            buf.push(vals[idx] as u8);
        }
        KeySlice::U8(vals, v, base) => {
            let idx = base + row;
            check_null!(v.is_valid(idx));
            buf.push(vals[idx]);
        }
        KeySlice::I16(vals, v, base) => {
            let idx = base + row;
            check_null!(v.is_valid(idx));
            buf.extend_from_slice(&vals[idx].to_le_bytes());
        }
        KeySlice::U16(vals, v, base) => {
            let idx = base + row;
            check_null!(v.is_valid(idx));
            buf.extend_from_slice(&vals[idx].to_le_bytes());
        }
        KeySlice::I32(vals, v, base) => {
            let idx = base + row;
            check_null!(v.is_valid(idx));
            buf.extend_from_slice(&vals[idx].to_le_bytes());
        }
        KeySlice::U32(vals, v, base) => {
            let idx = base + row;
            check_null!(v.is_valid(idx));
            buf.extend_from_slice(&vals[idx].to_le_bytes());
        }
        KeySlice::I64(vals, v, base) => {
            let idx = base + row;
            check_null!(v.is_valid(idx));
            buf.extend_from_slice(&vals[idx].to_le_bytes());
        }
        KeySlice::U64(vals, v, base) => {
            let idx = base + row;
            check_null!(v.is_valid(idx));
            buf.extend_from_slice(&vals[idx].to_le_bytes());
        }
        KeySlice::F32(vals, v, base) => {
            let idx = base + row;
            check_null!(v.is_valid(idx));
            buf.extend_from_slice(&canon_f32(vals[idx]).to_le_bytes());
        }
        KeySlice::F64(vals, v, base) => {
            let idx = base + row;
            check_null!(v.is_valid(idx));
            buf.extend_from_slice(&canon_f64(vals[idx]).to_le_bytes());
        }
        KeySlice::Utf8 { offsets, data, nulls, base } => {
            let idx = base + row;
            check_null!(nulls.is_none_or(|n| n.is_valid(idx)));
            let s = &data[offsets[idx] as usize..offsets[idx + 1] as usize];
            if !is_last {
                buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
            }
            buf.extend_from_slice(s);
        }
        KeySlice::LargeUtf8 { offsets, data, nulls, base } => {
            let idx = base + row;
            check_null!(nulls.is_none_or(|n| n.is_valid(idx)));
            let s = &data[offsets[idx] as usize..offsets[idx + 1] as usize];
            if !is_last {
                buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            }
            buf.extend_from_slice(s);
        }
        KeySlice::Axis { dimension, values } => {
            let (strip, origin) = strip.expect("axis key requires strip");
            let chunk_cell = strip.cells.start + row;
            let p = strip.chunk.shape.place(chunk_cell).plus(&strip.chunk.offset);
            let coord = (origin[dimension] + p[dimension] as u64) as usize;
            let sub = slice_from_array(values, 0);
            return encode_slice(&sub, coord, drop_nulls, is_last, None, buf);
        }
        KeySlice::Raster(labels) => {
            let (strip, origin) = strip.expect("raster key requires strip");
            let dims = strip.chunk.shape.len();
            let chunk_cell = strip.cells.start + row;
            let p = strip.chunk.shape.place(chunk_cell).plus(&strip.chunk.offset);
            let r = (origin[dims - 2] + p[dims - 2] as u64) as usize;
            let c = (origin[dims - 1] + p[dims - 1] as u64) as usize;
            let g = labels.runs(r, c..c + 1).next().map(|(_, _, g)| g).unwrap_or(KeyLayout::MISSING);
            if g == KeyLayout::MISSING {
                if drop_nulls {
                    return false;
                }
                buf.push(0);
                return true;
            }
            let sub = slice_from_array(&labels.values, 0);
            return encode_slice(&sub, g as usize, drop_nulls, is_last, None, buf);
        }
    }
    true
}

// ---------------------------------------------------------------------------
// State slot batch extension
// ---------------------------------------------------------------------------

fn push_zero_value(values: &mut Values<'static>) {
    match values {
        Values::Bool(v) => v.to_mut().push(0),
        Values::Int8(v) => v.to_mut().push(0),
        Values::Int16(v) => v.to_mut().push(0),
        Values::Int32(v) => v.to_mut().push(0),
        Values::Int64(v) => v.to_mut().push(0),
        Values::UInt8(v) => v.to_mut().push(0),
        Values::UInt16(v) => v.to_mut().push(0),
        Values::UInt32(v) => v.to_mut().push(0),
        Values::UInt64(v) => v.to_mut().push(0),
        Values::Float32(v) => v.to_mut().push(0.0),
        Values::Float64(v) => v.to_mut().push(0.0),
    }
}

fn extend_empty_state_slots(parts: &[Part], state_cols: &mut [Values<'static>], target_len: usize) {
    for (part, values) in parts.iter().zip(state_cols.iter_mut()) {
        if values.len() >= target_len {
            continue;
        }
        match part.kind {
            Kind::Sum | Kind::Count | Kind::Seen | Kind::WelfordCount | Kind::WelfordMean | Kind::WelfordM2 => {
                match values {
                    Values::Bool(v) => v.to_mut().resize(target_len, 0),
                    Values::Int8(v) => v.to_mut().resize(target_len, 0),
                    Values::Int16(v) => v.to_mut().resize(target_len, 0),
                    Values::Int32(v) => v.to_mut().resize(target_len, 0),
                    Values::Int64(v) => v.to_mut().resize(target_len, 0),
                    Values::UInt8(v) => v.to_mut().resize(target_len, 0),
                    Values::UInt16(v) => v.to_mut().resize(target_len, 0),
                    Values::UInt32(v) => v.to_mut().resize(target_len, 0),
                    Values::UInt64(v) => v.to_mut().resize(target_len, 0),
                    Values::Float32(v) => v.to_mut().resize(target_len, 0.0),
                    Values::Float64(v) => v.to_mut().resize(target_len, 0.0),
                }
            }
            Kind::Min => match values {
                Values::Bool(v) => v.to_mut().resize(target_len, 1),
                Values::Int8(v) => v.to_mut().resize(target_len, i8::MAX),
                Values::Int16(v) => v.to_mut().resize(target_len, i16::MAX),
                Values::Int32(v) => v.to_mut().resize(target_len, i32::MAX),
                Values::Int64(v) => v.to_mut().resize(target_len, i64::MAX),
                Values::UInt8(v) => v.to_mut().resize(target_len, u8::MAX),
                Values::UInt16(v) => v.to_mut().resize(target_len, u16::MAX),
                Values::UInt32(v) => v.to_mut().resize(target_len, u32::MAX),
                Values::UInt64(v) => v.to_mut().resize(target_len, u64::MAX),
                Values::Float32(v) => v.to_mut().resize(target_len, f32::INFINITY),
                Values::Float64(v) => v.to_mut().resize(target_len, f64::INFINITY),
            },
            Kind::Max => match values {
                Values::Bool(v) => v.to_mut().resize(target_len, 0),
                Values::Int8(v) => v.to_mut().resize(target_len, i8::MIN),
                Values::Int16(v) => v.to_mut().resize(target_len, i16::MIN),
                Values::Int32(v) => v.to_mut().resize(target_len, i32::MIN),
                Values::Int64(v) => v.to_mut().resize(target_len, i64::MIN),
                Values::UInt8(v) => v.to_mut().resize(target_len, u8::MIN),
                Values::UInt16(v) => v.to_mut().resize(target_len, u16::MIN),
                Values::UInt32(v) => v.to_mut().resize(target_len, u32::MIN),
                Values::UInt64(v) => v.to_mut().resize(target_len, u64::MIN),
                Values::Float32(v) => v.to_mut().resize(target_len, f32::NEG_INFINITY),
                Values::Float64(v) => v.to_mut().resize(target_len, f64::NEG_INFINITY),
            },
        }
    }
}

// ---------------------------------------------------------------------------
// HashGroup & HashFold
// ---------------------------------------------------------------------------

enum GroupTable {
    U64 { table: FlatU64Table, dicts: Vec<StringDict> },
    U128 { table: FlatU128Table, dicts: Vec<StringDict> },
    Bytes { table: FlatBytesTable, keys: Vec<KeyBuilder> },
}

struct HashGroup {
    table: GroupTable,
    parts: Vec<Values<'static>>,
}

impl HashGroup {
    fn new(key_plan: &KeyPlan, key_schema: &Schema, parts: &[Part]) -> Self {
        let table = match key_plan {
            KeyPlan::PackedU64(p) => GroupTable::U64 {
                table: FlatU64Table::new(),
                dicts: p.dict_large.iter().map(|&lg| StringDict::new(lg)).collect(),
            },
            KeyPlan::PackedU128(p) => GroupTable::U128 {
                table: FlatU128Table::new(),
                dicts: p.dict_large.iter().map(|&lg| StringDict::new(lg)).collect(),
            },
            KeyPlan::Bytes(_) => GroupTable::Bytes {
                table: FlatBytesTable::new(),
                keys: key_schema.fields().iter().map(|f| KeyBuilder::new(f.data_type())).collect(),
            },
        };
        HashGroup { table, parts: parts.iter().map(|p| Values::with_capacity(p.value_type, 0)).collect() }
    }

    fn len(&self) -> usize {
        match &self.table {
            GroupTable::U64 { table, .. } => table.len(),
            GroupTable::U128 { table, .. } => table.len(),
            GroupTable::Bytes { table, .. } => table.len(),
        }
    }

    fn bytes(&self) -> u64 {
        let table_bytes = match &self.table {
            GroupTable::U64 { table, dicts } => table.bytes() + dicts.iter().map(StringDict::bytes).sum::<u64>(),
            GroupTable::U128 { table, dicts } => table.bytes() + dicts.iter().map(StringDict::bytes).sum::<u64>(),
            GroupTable::Bytes { table, keys } => table.bytes() + keys.iter().map(KeyBuilder::bytes).sum::<u64>(),
        };
        let state_bytes: u64 = self.parts.iter().map(Values::bytes).sum();
        table_bytes + state_bytes
    }

    fn into_state(self, group: u32, key_plan: &KeyPlan, key_schema: &SchemaRef) -> Result<State> {
        let key_arrays = match (self.table, key_plan) {
            (GroupTable::U64 { table, dicts }, KeyPlan::PackedU64(plan)) => {
                unpack_packed_keys(plan, &dicts, table.len(), table.null_slot, |r, _| table.distinct[r])
            }
            (GroupTable::U128 { table, dicts }, KeyPlan::PackedU128(plan)) => {
                unpack_packed_keys(plan, &dicts, table.len(), None, |r, hi| {
                    if hi { table.distinct[r].1 } else { table.distinct[r].0 }
                })
            }
            (GroupTable::Bytes { keys, .. }, KeyPlan::Bytes(_)) => keys.into_iter().map(KeyBuilder::finish).collect(),
            _ => unreachable!("mismatched GroupTable and KeyPlan"),
        };
        let batch = RecordBatch::try_new(key_schema.clone(), key_arrays)?;
        Ok(State { group, block: None, columns: self.parts, keys: Some(batch), slots: None, lease: Lease::none() })
    }
}

/// Hash-table reduction implementing [`Reduction`] for general keys and multi-column `group_by`.
pub(crate) struct HashFold {
    spec: Arc<ReductionSpec>,
    layout: Layout,
    key_parts: Vec<HashKeyPart>,
    key_plan: KeyPlan,
    key_schema: SchemaRef,
    table_schema: SchemaRef,
    closes: Arc<[Rank]>,
    groups: Vec<Option<HashGroup>>,
    /// Reusable per-strip scratch buffers.
    key_buf: Vec<u8>,
    packed_lo: Vec<u64>,
    packed_hi: Vec<u64>,
    null_mask: Vec<u8>,
    slots_buf: Vec<u32>,
    rows_buf: Vec<u8>,
    masks: Vec<Vec<u8>>,
}

impl HashFold {
    pub(crate) fn new(spec: Arc<ReductionSpec>, layout: Layout, closes: Arc<[Rank]>) -> Result<Self> {
        let (key_parts, key_schema) = hash_parts(&spec)?;
        let ranges: Vec<Option<(i64, u32)>> = spec
            .keys
            .iter()
            .map(|(_, k)| match k {
                KeyLayout::Range { low, len, .. } if *len > 0 => Some((*low, *len)),
                _ => None,
            })
            .collect();
        let key_plan = choose_key_plan(&key_parts, &ranges, spec.drop_nulls);
        let table_schema =
            spec.table_schema().ok_or_else(|| Error::internal("hash reduction without a table schema"))?;
        let groups = (0..spec.groups).map(|_| None).collect();
        Ok(HashFold {
            spec,
            layout,
            key_parts,
            key_plan,
            key_schema,
            table_schema,
            closes,
            groups,
            key_buf: Vec::with_capacity(64),
            packed_lo: Vec::new(),
            packed_hi: Vec::new(),
            null_mask: Vec::new(),
            slots_buf: Vec::new(),
            rows_buf: Vec::new(),
            masks: Vec::new(),
        })
    }

    fn does_not_fit(&self, part: usize) -> Error {
        let reads = |(_, from): &(&nautilus_core::physical::Aggregate, &Source)| from.values == part;
        let name = self.spec.aggregates.iter().zip(&self.layout.sources).find(reads).map(|(a, _)| a.name.as_str());
        let (name, Part { kind, value_type, .. }) = (name.unwrap_or("rows"), self.layout.parts[part]);
        let (what, help) = match kind {
            Kind::Count => ("count", "cast it to a wider type"),
            _ => ("sum", "cast the column to float64"),
        };
        Error::data(format!("{name}: a {what} does not fit into {}; {help}", value_type.name()))
    }
}

/// Probes a single non-nullable primitive slice directly into `FlatU64Table` without an intermediate packing pass.
#[inline]
fn probe_direct_single<T: Copy>(
    table: &mut FlatU64Table,
    vals: &[T],
    selected: Option<&[u8]>,
    slots_buf: &mut [u32],
    rows_buf: &mut [u8],
    to_u64: impl Fn(T) -> u64,
) -> (bool, bool) {
    match selected {
        None => {
            for (dst, &val) in slots_buf.iter_mut().zip(vals) {
                *dst = table.get_or_insert(to_u64(val));
            }
            (!vals.is_empty(), true)
        }
        Some(sel) => {
            let mut any_kept = false;
            let mut all_kept = true;
            for (((dst, kept), &val), &s) in slots_buf.iter_mut().zip(rows_buf.iter_mut()).zip(vals).zip(sel) {
                if s != 0 {
                    *dst = table.get_or_insert(to_u64(val));
                    *kept = 1;
                    any_kept = true;
                } else {
                    *kept = 0;
                    all_kept = false;
                }
            }
            (any_kept, all_kept)
        }
    }
}

impl Reduction for HashFold {
    fn update(&mut self, strip: &Strip<'_>) -> Result<()> {
        if strip.cells.len() > nautilus_core::STRIP_CELLS {
            return Err(Error::internal("strip exceeds STRIP_CELLS"));
        }
        let len = strip.cells.len();
        if len == 0 {
            return Ok(());
        }
        let group_idx = self.spec.group_of_item[strip.chunk.item as usize] as usize;
        let drop_nulls = self.spec.drop_nulls;

        let group = self.groups[group_idx]
            .get_or_insert_with(|| HashGroup::new(&self.key_plan, &self.key_schema, &self.layout.parts));

        self.slots_buf.resize(len, 0);

        let (any_kept, all_kept) = match (&self.key_plan, &mut group.table) {
            (KeyPlan::PackedU64(plan), GroupTable::U64 { table, dicts }) => {
                // Fast single-column non-nullable direct slice probe (e.g. IPNetworkID).
                let direct_slice = if plan.fields.len() == 1
                    && drop_nulls
                    && plan.fields[0].range.is_none()
                    && plan.fields[0].dict_idx.is_none()
                {
                    if strip.selected.is_some() {
                        self.rows_buf.resize(len, 0);
                    }
                    Some(slice_from_strip(&plan.fields[0].part, strip))
                } else {
                    None
                };

                let direct_res = match &direct_slice {
                    Some(KeySlice::I32(vals, Valid::All, base)) => Some(probe_direct_single(
                        table,
                        &vals[*base..*base + len],
                        strip.selected,
                        &mut self.slots_buf[..len],
                        &mut self.rows_buf,
                        |x| x as u32 as u64,
                    )),
                    Some(KeySlice::I64(vals, Valid::All, base)) => Some(probe_direct_single(
                        table,
                        &vals[*base..*base + len],
                        strip.selected,
                        &mut self.slots_buf[..len],
                        &mut self.rows_buf,
                        |x| x as u64,
                    )),
                    Some(KeySlice::U32(vals, Valid::All, base)) => Some(probe_direct_single(
                        table,
                        &vals[*base..*base + len],
                        strip.selected,
                        &mut self.slots_buf[..len],
                        &mut self.rows_buf,
                        |x| x as u64,
                    )),
                    Some(KeySlice::U64(vals, Valid::All, base)) => Some(probe_direct_single(
                        table,
                        &vals[*base..*base + len],
                        strip.selected,
                        &mut self.slots_buf[..len],
                        &mut self.rows_buf,
                        |x| x,
                    )),
                    _ => None,
                };

                if let Some(res) = direct_res {
                    res
                } else {
                    self.packed_lo.clear();
                    self.packed_lo.resize(len, 0);
                    self.rows_buf.resize(len, 1);
                    let mut all_kept = true;
                    if let Some(sel) = strip.selected {
                        self.rows_buf[..len].copy_from_slice(sel);
                        all_kept = sel.iter().all(|&b| b != 0);
                    } else {
                        self.rows_buf[..len].fill(1);
                    }
                    if plan.single_nullable_u64 {
                        self.null_mask.resize(len, 0);
                    }

                    for (i, field) in plan.fields.iter().enumerate() {
                        let slice = slice_from_strip(&field.part, strip);
                        let null_bit = plan.null_bit_shift.map(|b| b + i as u32);
                        let nmask = plan.single_nullable_u64.then(|| &mut self.null_mask[..len]);
                        let dict = field.dict_idx.map(|di| &mut dicts[di]);
                        pack_field_into_word(
                            &slice,
                            field,
                            drop_nulls,
                            null_bit,
                            dict,
                            PackTarget {
                                out: &mut self.packed_lo[..len],
                                null_out: None,
                                kept: &mut self.rows_buf[..len],
                                all_kept: &mut all_kept,
                                single_null_mask: nmask,
                            },
                        )?;
                    }

                    let mut any_kept = false;
                    if plan.single_nullable_u64 {
                        if all_kept {
                            for row in 0..len {
                                self.slots_buf[row] = if self.null_mask[row] != 0 {
                                    table.get_or_insert_null()
                                } else {
                                    table.get_or_insert(self.packed_lo[row])
                                };
                            }
                            any_kept = true;
                        } else {
                            for row in 0..len {
                                if self.rows_buf[row] != 0 {
                                    self.slots_buf[row] = if self.null_mask[row] != 0 {
                                        table.get_or_insert_null()
                                    } else {
                                        table.get_or_insert(self.packed_lo[row])
                                    };
                                    any_kept = true;
                                }
                            }
                        }
                    } else if all_kept {
                        for (dst, &k) in self.slots_buf[..len].iter_mut().zip(&self.packed_lo[..len]) {
                            *dst = table.get_or_insert(k);
                        }
                        any_kept = true;
                    } else {
                        for row in 0..len {
                            if self.rows_buf[row] != 0 {
                                self.slots_buf[row] = table.get_or_insert(self.packed_lo[row]);
                                any_kept = true;
                            }
                        }
                    }
                    (any_kept, all_kept)
                }
            }
            (KeyPlan::PackedU128(plan), GroupTable::U128 { table, dicts }) => {
                self.packed_lo.clear();
                self.packed_lo.resize(len, 0);
                self.packed_hi.clear();
                self.packed_hi.resize(len, 0);
                self.rows_buf.resize(len, 1);
                let mut all_kept = true;
                if let Some(sel) = strip.selected {
                    self.rows_buf[..len].copy_from_slice(sel);
                    all_kept = sel.iter().all(|&b| b != 0);
                } else {
                    self.rows_buf[..len].fill(1);
                }

                for (i, field) in plan.fields.iter().enumerate() {
                    let slice = slice_from_strip(&field.part, strip);
                    let null_bit = plan.null_bit_shift.map(|b| b + i as u32);
                    let dict = field.dict_idx.map(|di| &mut dicts[di]);
                    let field_hi = field.shift >= 64;
                    let null_hi = null_bit.is_some_and(|b| b >= 64);
                    let (out, null_out) = match (field_hi, null_bit.is_some() && field_hi != null_hi) {
                        (false, false) => (&mut self.packed_lo[..len], None),
                        (true, false) => (&mut self.packed_hi[..len], None),
                        (false, true) => (&mut self.packed_lo[..len], Some(&mut self.packed_hi[..len])),
                        (true, true) => (&mut self.packed_hi[..len], Some(&mut self.packed_lo[..len])),
                    };
                    pack_field_into_word(
                        &slice,
                        field,
                        drop_nulls,
                        null_bit,
                        dict,
                        PackTarget {
                            out,
                            null_out,
                            kept: &mut self.rows_buf[..len],
                            all_kept: &mut all_kept,
                            single_null_mask: None,
                        },
                    )?;
                }

                let mut any_kept = false;
                if all_kept {
                    for ((dst, &lo), &hi) in
                        self.slots_buf[..len].iter_mut().zip(&self.packed_lo[..len]).zip(&self.packed_hi[..len])
                    {
                        *dst = table.get_or_insert(lo, hi);
                    }
                    any_kept = true;
                } else {
                    for row in 0..len {
                        if self.rows_buf[row] != 0 {
                            self.slots_buf[row] = table.get_or_insert(self.packed_lo[row], self.packed_hi[row]);
                            any_kept = true;
                        }
                    }
                }
                (any_kept, all_kept)
            }
            (KeyPlan::Bytes(plan), GroupTable::Bytes { table, keys }) => {
                let origin = self.spec.grid.origin(strip.chunk.item, strip.chunk.block);
                let slices: Vec<KeySlice<'_>> = self.key_parts.iter().map(|p| slice_from_strip(p, strip)).collect();
                let last_ord = plan.encode_order.len().saturating_sub(1);
                let strip_ctx = Some((strip, origin.as_slice()));

                self.rows_buf.resize(len, 0);
                let mut any_kept = false;
                let mut all_kept = true;

                for row in 0..len {
                    if strip.selected.is_some_and(|sel| sel[row] == 0) {
                        self.rows_buf[row] = 0;
                        all_kept = false;
                        continue;
                    }
                    self.key_buf.clear();
                    let mut valid_key = true;
                    for (ord_i, &col_i) in plan.encode_order.iter().enumerate() {
                        if !encode_slice(
                            &slices[col_i],
                            row,
                            drop_nulls,
                            ord_i == last_ord,
                            strip_ctx,
                            &mut self.key_buf,
                        ) {
                            valid_key = false;
                            break;
                        }
                    }
                    if !valid_key {
                        self.rows_buf[row] = 0;
                        all_kept = false;
                        continue;
                    }
                    let (slot, is_new) = table.get_or_insert(&self.key_buf)?;
                    if is_new {
                        for (builder, slice) in keys.iter_mut().zip(&slices) {
                            builder.push_from_slice(slice, row, strip_ctx);
                        }
                    }
                    self.slots_buf[row] = slot;
                    self.rows_buf[row] = 1;
                    any_kept = true;
                }
                (any_kept, all_kept)
            }
            _ => unreachable!("mismatched KeyPlan and GroupTable"),
        };

        if !any_kept {
            return Ok(());
        }

        // Batch-extend state arrays once per strip to match any newly discovered groups.
        let total_groups = group.len();
        extend_empty_state_slots(&self.layout.parts, &mut group.parts, total_groups);

        let rows = (!all_kept).then(|| &self.rows_buf[..len]);
        let slots = Slots::Index(&self.slots_buf[..len]);
        if !all_kept {
            self.masks.resize_with(strip.columns.len(), Vec::new);
            for (column, mask) in strip.columns.iter().zip(&mut self.masks) {
                if let Some(valid) = &column.valid {
                    mask.clear();
                    mask.extend(self.rows_buf[..len].iter().zip(valid.iter()).map(|(a, b)| a & b));
                }
            }
        }

        let mut parts = self.layout.parts.iter().zip(&mut group.parts).enumerate().peekable();
        while let Some((at, (part, state))) = parts.next() {
            let column = part.column.map(|col_idx| {
                let col = &strip.columns[col_idx];
                let mask = if all_kept {
                    col.valid.as_deref()
                } else if col.valid.is_some() {
                    Some(&self.masks[col_idx][..])
                } else {
                    rows
                };
                (col, mask)
            });
            let kept = match column {
                Some((_, mask)) => mask,
                None => rows,
            };
            let mean = |(_, (next, _)): &(usize, (&Part, &mut Values<'static>))| {
                (part.kind, part.value_type) == (Kind::Count, ValueType::Int64)
                    && **next == Part { kind: Kind::Sum, column: part.column, value_type: ValueType::Float64 }
            };
            if let (Some((column, _)), Some((_, (_, sums)))) = (column, parts.next_if(mean)) {
                kernels::sum_and_count(slots, kept, &column.values, sums, state);
                continue;
            }
            if part.kind == Kind::WelfordCount {
                let Some((column, _)) = column else { return Err(Error::internal("welford without column")) };
                let (_, (_, means)) = parts.next().ok_or_else(|| Error::internal("missing welford mean"))?;
                let (_, (_, m2s)) = parts.next().ok_or_else(|| Error::internal("missing welford m2"))?;
                kernels::welford_update(slots, kept, &column.values, state, means, m2s);
                continue;
            }
            let fits = match (part.kind, column) {
                (Kind::Count, _) => kernels::count(slots, kept, len, state),
                (Kind::Seen, _) => {
                    kernels::see(slots, kept, len, state);
                    true
                }
                (Kind::Sum, Some((column, _))) => kernels::sum(slots, kept, &column.values, state),
                (Kind::Min, Some((column, _))) => {
                    kernels::extreme::<false>(slots, kept, &column.values, state);
                    true
                }
                (Kind::Max, Some((column, _))) => {
                    kernels::extreme::<true>(slots, kept, &column.values, state);
                    true
                }
                (Kind::WelfordCount | Kind::WelfordMean | Kind::WelfordM2, _) => {
                    return Err(Error::internal("unexpected standalone welford part"));
                }
                (_, None) => return Err(Error::internal("a part without a column")),
            };
            if !fits {
                return Err(self.does_not_fit(at));
            }
        }
        Ok(())
    }

    fn merge(&mut self, state: State) -> Result<()> {
        let group_idx = state.group as usize;
        if state.block.is_some() || group_idx >= self.groups.len() {
            return Err(Error::internal("a state of another hash reduction"));
        }
        let Some(keys_batch) = state.keys else {
            return Err(Error::internal("hash reduction merge received state without keys"));
        };
        let n = keys_batch.num_rows();
        if n == 0 {
            return Ok(());
        }
        if keys_batch.num_columns() != self.key_parts.len()
            || state.columns.len() != self.layout.parts.len()
            || state.columns.iter().zip(&self.layout.parts).any(|(c, p)| c.value_type() != p.value_type || c.len() != n)
        {
            return Err(Error::internal("a state of another hash reduction"));
        }
        let group = self.groups[group_idx]
            .get_or_insert_with(|| HashGroup::new(&self.key_plan, &self.key_schema, &self.layout.parts));
        let drop_nulls = self.spec.drop_nulls;

        let mut dst_slots = vec![0u32; n];
        match (&self.key_plan, &mut group.table) {
            (KeyPlan::PackedU64(plan), GroupTable::U64 { table, dicts }) => {
                self.packed_lo.clear();
                self.packed_lo.resize(n, 0);
                self.rows_buf.resize(n, 1);
                self.rows_buf[..n].fill(1);
                let mut all_kept = true;
                if plan.single_nullable_u64 {
                    self.null_mask.resize(n, 0);
                }
                for (i, (field, col)) in plan.fields.iter().zip(keys_batch.columns()).enumerate() {
                    let slice = slice_from_array(col, 0);
                    let null_bit = plan.null_bit_shift.map(|b| b + i as u32);
                    let nmask = plan.single_nullable_u64.then(|| &mut self.null_mask[..n]);
                    let dict = field.dict_idx.map(|di| &mut dicts[di]);
                    pack_field_into_word(
                        &slice,
                        field,
                        drop_nulls,
                        null_bit,
                        dict,
                        PackTarget {
                            out: &mut self.packed_lo[..n],
                            null_out: None,
                            kept: &mut self.rows_buf[..n],
                            all_kept: &mut all_kept,
                            single_null_mask: nmask,
                        },
                    )?;
                }
                if plan.single_nullable_u64 {
                    for row in 0..n {
                        dst_slots[row] = if self.null_mask[row] != 0 {
                            table.get_or_insert_null()
                        } else {
                            table.get_or_insert(self.packed_lo[row])
                        };
                    }
                } else {
                    for (dst, &k) in dst_slots.iter_mut().zip(&self.packed_lo[..n]) {
                        *dst = table.get_or_insert(k);
                    }
                }
            }
            (KeyPlan::PackedU128(plan), GroupTable::U128 { table, dicts }) => {
                self.packed_lo.clear();
                self.packed_lo.resize(n, 0);
                self.packed_hi.clear();
                self.packed_hi.resize(n, 0);
                self.rows_buf.resize(n, 1);
                self.rows_buf[..n].fill(1);
                let mut all_kept = true;
                for (i, (field, col)) in plan.fields.iter().zip(keys_batch.columns()).enumerate() {
                    let slice = slice_from_array(col, 0);
                    let null_bit = plan.null_bit_shift.map(|b| b + i as u32);
                    let dict = field.dict_idx.map(|di| &mut dicts[di]);
                    let field_hi = field.shift >= 64;
                    let null_hi = null_bit.is_some_and(|b| b >= 64);
                    let (out, null_out) = match (field_hi, null_bit.is_some() && field_hi != null_hi) {
                        (false, false) => (&mut self.packed_lo[..n], None),
                        (true, false) => (&mut self.packed_hi[..n], None),
                        (false, true) => (&mut self.packed_lo[..n], Some(&mut self.packed_hi[..n])),
                        (true, true) => (&mut self.packed_hi[..n], Some(&mut self.packed_lo[..n])),
                    };
                    pack_field_into_word(
                        &slice,
                        field,
                        drop_nulls,
                        null_bit,
                        dict,
                        PackTarget {
                            out,
                            null_out,
                            kept: &mut self.rows_buf[..n],
                            all_kept: &mut all_kept,
                            single_null_mask: None,
                        },
                    )?;
                }
                for ((dst, &lo), &hi) in dst_slots.iter_mut().zip(&self.packed_lo[..n]).zip(&self.packed_hi[..n]) {
                    *dst = table.get_or_insert(lo, hi);
                }
            }
            (KeyPlan::Bytes(plan), GroupTable::Bytes { table, keys }) => {
                let slices: Vec<KeySlice<'_>> = keys_batch.columns().iter().map(|c| slice_from_array(c, 0)).collect();
                let last_ord = plan.encode_order.len().saturating_sub(1);
                for (row, dst) in dst_slots.iter_mut().enumerate().take(n) {
                    self.key_buf.clear();
                    for (ord_i, &col_i) in plan.encode_order.iter().enumerate() {
                        encode_slice(&slices[col_i], row, drop_nulls, ord_i == last_ord, None, &mut self.key_buf);
                    }
                    let (slot, is_new) = table.get_or_insert(&self.key_buf)?;
                    if is_new {
                        for (builder, slice) in keys.iter_mut().zip(&slices) {
                            builder.push_from_slice(slice, row, None);
                        }
                    }
                    *dst = slot;
                }
            }
            _ => unreachable!("mismatched KeyPlan and GroupTable"),
        }

        let total_groups = group.len();
        extend_empty_state_slots(&self.layout.parts, &mut group.parts, total_groups);

        // Merge incoming state columns into destination slots.
        let mut iter = self.layout.parts.iter().zip(&mut group.parts).zip(&state.columns).enumerate();
        while let Some((at, ((part, into), from))) = iter.next() {
            match part.kind {
                Kind::Sum | Kind::Count => {
                    if !kernels::add_indexed(into, from, &dst_slots) {
                        return Err(self.does_not_fit(at));
                    }
                }
                Kind::Min => kernels::extreme::<false>(Slots::Index(&dst_slots), None, from, into),
                Kind::Max | Kind::Seen => kernels::extreme::<true>(Slots::Index(&dst_slots), None, from, into),
                Kind::WelfordCount => {
                    let (_, ((_, mean_into), mean_from)) =
                        iter.next().ok_or_else(|| Error::internal("missing welford mean in hash merge"))?;
                    let (_, ((_, m2_into), m2_from)) =
                        iter.next().ok_or_else(|| Error::internal("missing welford m2 in hash merge"))?;
                    kernels::welford_merge_indexed(into, mean_into, m2_into, from, mean_from, m2_from, &dst_slots);
                }
                Kind::WelfordMean | Kind::WelfordM2 => {
                    return Err(Error::internal("unexpected standalone welford part in hash merge"));
                }
            }
        }
        Ok(())
    }

    fn close(&mut self, mark: Rank) -> Result<Vec<State>> {
        let mut states = vec![];
        for (group, (slot, &rank)) in self.groups.iter_mut().zip(self.closes.iter()).enumerate() {
            if rank <= mark
                && let Some(built) = slot.take()
            {
                states.push(built.into_state(group as u32, &self.key_plan, &self.key_schema)?);
            }
        }
        Ok(states)
    }

    fn take(&mut self, group: u32) -> Option<State> {
        let built = self.groups.get_mut(group as usize)?.take()?;
        built.into_state(group, &self.key_plan, &self.key_schema).ok()
    }

    fn finish(&self, state: State) -> Result<ResultPart> {
        let Some(keys_batch) = state.keys else {
            return Err(Error::internal("hash reduction finish received state without keys"));
        };
        let n = keys_batch.num_rows();
        if n == 0 {
            return Ok(ResultPart {
                data: ResultData::Table(RecordBatch::new_empty(self.table_schema.clone())),
                lease: state.lease,
            });
        }
        let of_group = UInt32Array::from(vec![state.group; n]);
        let mut out_columns: Vec<ArrayRef> = Vec::with_capacity(self.table_schema.fields().len());
        for (_, values) in &self.spec.group_keys {
            out_columns.push(take(values, &of_group, None)?);
        }
        out_columns.extend(keys_batch.columns().iter().cloned());

        let mut parts: Vec<_> = state.columns.into_iter().map(Some).collect();
        let mut results: Vec<Option<ArrayRef>> = vec![None; self.spec.aggregates.len()];
        for at in finishing_order(&self.spec) {
            let (aggregate, Source { values, marks, last }) = (&self.spec.aggregates[at], self.layout.sources[at]);
            let valid = (aggregate.function != Function::Count).then(|| {
                let mut valid = vec![0; n];
                match aggregate.function {
                    Function::Var | Function::Std => {
                        if let Some(counts) = &parts[marks] {
                            kernels::mark_at_least(counts, 2, &mut valid);
                        }
                    }
                    Function::VarPop | Function::StdPop => {
                        if let Some(counts) = &parts[marks] {
                            kernels::mark_at_least(counts, 1, &mut valid);
                        }
                    }
                    _ => {
                        parts[marks].iter().for_each(|marks| kernels::mark(marks, &mut valid));
                    }
                }
                valid
            });
            let part = if last { parts[values].take() } else { parts[values].clone() };
            let mut part = part.ok_or_else(|| Error::internal("a part was taken before its last reader"))?;
            match (aggregate.function, &parts[marks]) {
                (Function::Mean, Some(counts)) => kernels::divide(&mut part, counts),
                (Function::Var, Some(counts)) => kernels::welford_finish(&mut part, counts, 1, false),
                (Function::VarPop, Some(counts)) => kernels::welford_finish(&mut part, counts, 0, false),
                (Function::Std, Some(counts)) => kernels::welford_finish(&mut part, counts, 1, true),
                (Function::StdPop, Some(counts)) => kernels::welford_finish(&mut part, counts, 0, true),
                _ => {}
            }
            if part.value_type() != aggregate.result {
                part = kernels::cast(&part, valid.as_deref(), aggregate.result).ok_or_else(|| {
                    let (name, to) = (&aggregate.name, aggregate.result.name());
                    Error::data(format!("{name}: a value does not fit into {to}; cast it to a wider type"))
                })?;
            }
            results[at] = Some(part.into_arrow(valid.as_deref()));
        }
        out_columns.extend(results.into_iter().flatten());
        let batch = RecordBatch::try_new(self.table_schema.clone(), out_columns)?;
        Ok(ResultPart { data: ResultData::Table(batch), lease: state.lease })
    }

    fn state_bytes(&self) -> u64 {
        self.groups.iter().flatten().map(HashGroup::bytes).sum()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{Array, Int32Array, Int64Array, StringArray};
    use arrow::datatypes::DataType;
    use nautilus_core::physical::{Aggregate, Function, HashKeyPart, KeyLayout, Place, ReductionSpec};
    use nautilus_core::{Axis, BlockGrid, Chunk, Column, ResultData, Shape, Strip, ValueType, Values};

    use super::*;
    use crate::build;

    fn hash_spec(keys: Vec<(&str, KeyLayout)>, columns: Vec<ValueType>, drop_nulls: bool) -> Arc<ReductionSpec> {
        let axes = [1, 1000].map(|c| Axis { starts: vec![0, c] });
        Arc::new(ReductionSpec {
            group_of_item: vec![0].into(),
            group_keys: vec![],
            groups: 1,
            keys: keys.into_iter().map(|(n, k)| (n.to_string(), k)).collect(),
            aggregates: vec![
                Aggregate { name: "n".into(), function: Function::Count, column: None, result: ValueType::Int64 },
                Aggregate { name: "s".into(), function: Function::Sum, column: Some(0), result: ValueType::Float64 },
                Aggregate { name: "sd".into(), function: Function::Std, column: Some(0), result: ValueType::Float64 },
            ],
            columns,
            grid: Arc::new(BlockGrid { axes: axes.into(), item_axis: None }),
            drop_nulls,
        })
    }

    #[test]
    fn packed_u64_single_nullable_and_merge() {
        // Single 64-bit key with drop_nulls=false exercises FlatU64Table::null_slot.
        let spec = hash_spec(
            vec![("k", KeyLayout::Hash(HashKeyPart::Cell { column: 1, value_type: ValueType::Int64 }))],
            vec![ValueType::Float64, ValueType::Int64],
            false,
        );
        let (parts, _) = hash_parts(&spec).unwrap();
        assert!(matches!(choose_key_plan(&parts, &[None], false), KeyPlan::PackedU64(p) if p.single_nullable_u64));

        let mut a = build(&spec, Place::Whole, vec![1].into()).unwrap();
        let mut b = build(&spec, Place::Whole, vec![1].into()).unwrap();
        let chunk = Chunk {
            item: 0,
            block: 0,
            offset: Shape::zeros(2),
            shape: Shape::new(&[1, 4]),
            selected: None,
            columns: vec![],
            extra: vec![],
        };
        let cols_a = [
            Column::dense(Values::Float64(vec![10.0, 20.0, 30.0, 40.0].into()), 2),
            Column {
                valid: Some(vec![1u8, 0, 1, 0].into()),
                ..Column::dense(Values::Int64(vec![100, 0, -5, 999].into()), 2)
            },
        ];
        a.update(&Strip { chunk: &chunk, cells: 0..4, selected: None, columns: &cols_a }).unwrap();

        let cols_b = [
            Column::dense(Values::Float64(vec![50.0, 60.0, 70.0, 80.0].into()), 2),
            Column {
                valid: Some(vec![0u8, 1, 1, 1].into()),
                ..Column::dense(Values::Int64(vec![0, 100, 200, -5].into()), 2)
            },
        ];
        b.update(&Strip { chunk: &chunk, cells: 0..4, selected: None, columns: &cols_b }).unwrap();

        let mut merger = build(&spec, Place::Whole, vec![Rank::MAX].into()).unwrap();
        merger.merge(a.close(1).unwrap().remove(0)).unwrap();
        merger.merge(b.close(1).unwrap().remove(0)).unwrap();
        let taken = merger.take(0).unwrap();
        let ResultData::Table(batch) = merger.finish(taken).unwrap().data else { panic!("expected table") };
        assert_eq!(batch.num_rows(), 4); // NULL, 100, -5, 200
        let ks = batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
        let ns = batch.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
        let mut by_key = std::collections::HashMap::new();
        for i in 0..batch.num_rows() {
            by_key.insert(if ks.is_null(i) { None } else { Some(ks.value(i)) }, ns.value(i));
        }
        assert_eq!(by_key.get(&None), Some(&3));
        assert_eq!(by_key.get(&Some(100)), Some(&2));
        assert_eq!(by_key.get(&Some(-5)), Some(&2));
        assert_eq!(by_key.get(&Some(200)), Some(&1));
    }

    #[test]
    fn packed_u64_string_dict_with_range_keys_and_oob_check() {
        // Mirrors trips-od-matrix: (Utf8, Range(i32, 1..266), Range(i32, 1..266)) = 32 + 9 + 9 = 50 bits -> PackedU64.
        let spec = hash_spec(
            vec![
                ("prov", KeyLayout::Hash(HashKeyPart::Extra { index: 0, data_type: DataType::Utf8 })),
                ("pu", KeyLayout::Range { column: 1, low: 1, len: 265, value_type: ValueType::Int32 }),
                ("do", KeyLayout::Range { column: 2, low: 1, len: 265, value_type: ValueType::Int32 }),
            ],
            vec![ValueType::Float64, ValueType::Int32, ValueType::Int32],
            true,
        );
        let (parts, _) = hash_parts(&spec).unwrap();
        let ranges = vec![None, Some((1, 265)), Some((1, 265))];
        assert!(matches!(choose_key_plan(&parts, &ranges, true), KeyPlan::PackedU64(_)));

        let mut w1 = build(&spec, Place::Whole, vec![1].into()).unwrap();
        let mut w2 = build(&spec, Place::Whole, vec![1].into()).unwrap();

        let make_chunk = |provs: Vec<&str>| Chunk {
            item: 0,
            block: 0,
            offset: Shape::zeros(2),
            shape: Shape::new(&[1, provs.len() as u32]),
            selected: None,
            columns: vec![],
            extra: vec![Arc::new(StringArray::from(provs))],
        };
        let c1 = make_chunk(vec!["HV0003", "HV0005", "HV0003"]);
        let cols1 = [
            Column::dense(Values::Float64(vec![12.0, 25.0, 18.0].into()), 2),
            Column::dense(Values::Int32(vec![10, 265, 10].into()), 2),
            Column::dense(Values::Int32(vec![20, 1, 20].into()), 2),
        ];
        w1.update(&Strip { chunk: &c1, cells: 0..3, selected: None, columns: &cols1 }).unwrap();

        let c2 = make_chunk(vec!["HV0003", "HV0002"]);
        let cols2 = [
            Column::dense(Values::Float64(vec![30.0, 9.0].into()), 2),
            Column::dense(Values::Int32(vec![10, 42].into()), 2),
            Column::dense(Values::Int32(vec![20, 99].into()), 2),
        ];
        w2.update(&Strip { chunk: &c2, cells: 0..2, selected: None, columns: &cols2 }).unwrap();

        let mut merger = build(&spec, Place::Whole, vec![Rank::MAX].into()).unwrap();
        merger.merge(w1.close(1).unwrap().remove(0)).unwrap();
        merger.merge(w2.close(1).unwrap().remove(0)).unwrap();
        let taken = merger.take(0).unwrap();
        let ResultData::Table(batch) = merger.finish(taken).unwrap().data else { panic!("expected table") };
        assert_eq!(batch.num_rows(), 3);
        let provs = batch.column(0).as_any().downcast_ref::<StringArray>().unwrap();
        let pus = batch.column(1).as_any().downcast_ref::<Int32Array>().unwrap();
        let dos = batch.column(2).as_any().downcast_ref::<Int32Array>().unwrap();
        let ns = batch.column(3).as_any().downcast_ref::<Int64Array>().unwrap();
        let mut found = std::collections::HashMap::new();
        for i in 0..batch.num_rows() {
            found.insert((provs.value(i).to_string(), pus.value(i), dos.value(i)), ns.value(i));
        }
        assert_eq!(found.get(&("HV0003".into(), 10, 20)), Some(&3));
        assert_eq!(found.get(&("HV0005".into(), 265, 1)), Some(&1));
        assert_eq!(found.get(&("HV0002".into(), 42, 99)), Some(&1));

        // Out-of-range value is rejected cleanly.
        let mut bad = build(&spec, Place::Whole, vec![1].into()).unwrap();
        let c_bad = make_chunk(vec!["HV0003"]);
        let cols_bad = [
            Column::dense(Values::Float64(vec![1.0].into()), 2),
            Column::dense(Values::Int32(vec![300].into()), 2),
            Column::dense(Values::Int32(vec![1].into()), 2),
        ];
        assert!(bad.update(&Strip { chunk: &c_bad, cells: 0..1, selected: None, columns: &cols_bad }).is_err());
    }

    #[test]
    fn packed_u128_with_nulls_and_string_dict() {
        // (Utf8, Int32, Int32) without range stats + drop_nulls=false -> 96 + 3 = 99 bits -> PackedU128.
        let spec = hash_spec(
            vec![
                ("s", KeyLayout::Hash(HashKeyPart::Extra { index: 0, data_type: DataType::Utf8 })),
                ("a", KeyLayout::Hash(HashKeyPart::Cell { column: 1, value_type: ValueType::Int32 })),
                ("b", KeyLayout::Hash(HashKeyPart::Cell { column: 2, value_type: ValueType::Int32 })),
            ],
            vec![ValueType::Float64, ValueType::Int32, ValueType::Int32],
            false,
        );
        let (parts, _) = hash_parts(&spec).unwrap();
        assert!(matches!(choose_key_plan(&parts, &[None, None, None], false), KeyPlan::PackedU128(_)));

        let mut w1 = build(&spec, Place::Whole, vec![1].into()).unwrap();
        let mut w2 = build(&spec, Place::Whole, vec![1].into()).unwrap();

        let c1 = Chunk {
            item: 0,
            block: 0,
            offset: Shape::zeros(2),
            shape: Shape::new(&[1, 3]),
            selected: None,
            columns: vec![],
            extra: vec![Arc::new(StringArray::from(vec![Some("alpha"), None, Some("")]))],
        };
        let cols1 = [
            Column::dense(Values::Float64(vec![1.0, 2.0, 3.0].into()), 2),
            Column { valid: Some(vec![1u8, 1, 0].into()), ..Column::dense(Values::Int32(vec![10, 10, 0].into()), 2) },
            Column::dense(Values::Int32(vec![20, 20, 20].into()), 2),
        ];
        w1.update(&Strip { chunk: &c1, cells: 0..3, selected: None, columns: &cols1 }).unwrap();

        let c2 = Chunk {
            item: 0,
            block: 0,
            offset: Shape::zeros(2),
            shape: Shape::new(&[1, 2]),
            selected: None,
            columns: vec![],
            extra: vec![Arc::new(StringArray::from(vec![None, Some("")]))],
        };
        let cols2 = [
            Column::dense(Values::Float64(vec![4.0, 5.0].into()), 2),
            Column { valid: Some(vec![1u8, 0].into()), ..Column::dense(Values::Int32(vec![10, 99].into()), 2) },
            Column::dense(Values::Int32(vec![20, 20].into()), 2),
        ];
        w2.update(&Strip { chunk: &c2, cells: 0..2, selected: None, columns: &cols2 }).unwrap();

        let mut merger = build(&spec, Place::Whole, vec![Rank::MAX].into()).unwrap();
        merger.merge(w1.close(1).unwrap().remove(0)).unwrap();
        merger.merge(w2.close(1).unwrap().remove(0)).unwrap();
        let taken = merger.take(0).unwrap();
        let ResultData::Table(batch) = merger.finish(taken).unwrap().data else { panic!("expected table") };
        assert_eq!(batch.num_rows(), 3);
        let ss = batch.column(0).as_any().downcast_ref::<StringArray>().unwrap();
        let a_col = batch.column(1).as_any().downcast_ref::<Int32Array>().unwrap();
        let ns = batch.column(3).as_any().downcast_ref::<Int64Array>().unwrap();
        let mut found = std::collections::HashMap::new();
        for i in 0..batch.num_rows() {
            let s = (!ss.is_null(i)).then(|| ss.value(i).to_string());
            let a = (!a_col.is_null(i)).then(|| a_col.value(i));
            found.insert((s, a), ns.value(i));
        }
        assert_eq!(found.get(&(Some("alpha".into()), Some(10))), Some(&1));
        assert_eq!(found.get(&(None, Some(10))), Some(&2));
        assert_eq!(found.get(&(Some("".into()), None)), Some(&2));
    }

    #[test]
    fn flat_bytes_table_distinguishes_empty_string_from_null_and_grows() {
        // Single Utf8 column with drop_nulls=false uses FlatBytesTable directly.
        let spec = hash_spec(
            vec![("s", KeyLayout::Hash(HashKeyPart::Extra { index: 0, data_type: DataType::Utf8 }))],
            vec![ValueType::Float64],
            false,
        );
        let (parts, _) = hash_parts(&spec).unwrap();
        assert!(matches!(choose_key_plan(&parts, &[None], false), KeyPlan::Bytes(_)));

        let mut red = build(&spec, Place::Whole, vec![1].into()).unwrap();
        // 100 distinct keys forces FlatBytesTable::grow past INITIAL_CAP (64).
        let mut vals_s: Vec<Option<String>> = (0..100).map(|i| Some(format!("k{i:03}"))).collect();
        vals_s.push(Some(String::new()));
        vals_s.push(None);
        vals_s.push(Some(String::new()));
        vals_s.push(None);
        let n = vals_s.len();
        let chunk = Chunk {
            item: 0,
            block: 0,
            offset: Shape::zeros(2),
            shape: Shape::new(&[1, n as u32]),
            selected: None,
            columns: vec![],
            extra: vec![Arc::new(StringArray::from(vals_s))],
        };
        let cols = [Column::dense(Values::Float64(vec![1.0; n].into()), 2)];
        red.update(&Strip { chunk: &chunk, cells: 0..n, selected: None, columns: &cols }).unwrap();
        let state = red.close(1).unwrap().remove(0);
        let ResultData::Table(batch) = red.finish(state).unwrap().data else { panic!("expected table") };
        assert_eq!(batch.num_rows(), 102);
        let ss = batch.column(0).as_any().downcast_ref::<StringArray>().unwrap();
        let ns = batch.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
        let mut empty_n = 0;
        let mut null_n = 0;
        for i in 0..batch.num_rows() {
            if ss.is_null(i) {
                null_n = ns.value(i);
            } else if ss.value(i).is_empty() {
                empty_n = ns.value(i);
            }
        }
        assert_eq!(empty_n, 2);
        assert_eq!(null_n, 2);
    }
}
