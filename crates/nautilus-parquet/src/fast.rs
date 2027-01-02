//! Fast direct Parquet page decoding for filtered queries over flat, non-null numeric columns.
//!
//! When a row group's column chunk is flat (`max_rep_level == 0`) and guaranteed non-null
//! (`max_def_level == 0` or `statistics.null_count == Some(0)`), this module bypasses Arrow's
//! `RowSelection` dispatch overhead in two ways:
//!
//! 1. **Dictionary-pushed filtering** ([`try_dict_filter_column`]): evaluates a single-column filter
//!    expression once against the dictionary page (hundreds to thousands of entries instead of
//!    millions of rows), prunes entire row groups when no dictionary entry matches, and scans
//!    bit-packed RLE indices directly to collect matching row numbers and values.
//! 2. **Sparse RLE-skip / PLAIN gather** ([`try_gather_column`]): decodes payload columns only at
//!    matching row indices by advancing bit offsets over skipped runs and looking up dictionary or
//!    `PLAIN` values only for kept rows.
//!
//! Any column that is nullable with nulls, non-numeric, or uses another encoding returns `None` /
//! [`FastFilterResult::Unsupported`] so the caller falls back seamlessly to `parquet-rs`.

use std::sync::Arc;

use arrow::datatypes::DataType;
use nautilus_core::{Chunk, Column, Error, Program, Result, Shape, ValueType, Values};
use parquet::basic::{Encoding, Type as PhysicalType};
use parquet::column::page::{Page, PageReader};
use parquet::file::metadata::RowGroupMetaData;
use parquet::file::reader::{ChunkReader, SerializedPageReader};

use crate::filter::MAX_BUFFERED_FILTER_ROWS;

/// Outcome of attempting direct dictionary-pushed filtering on a single column chunk.
pub(crate) enum FastFilterResult {
    /// Filter succeeded and kept at most the selectivity threshold of rows.
    Matched {
        /// Sorted row indices within the row group that matched.
        kept_rows: Vec<u32>,
        /// Kept values of the filter column (only populated when `need_values` was true).
        values: Option<Values<'static>>,
    },
    /// Selectivity exceeded the early-bailout threshold; caller should fall back to single-pass decode.
    TooMany,
    /// Column chunk is not eligible for direct dictionary filtering (e.g., not dictionary-encoded,
    /// nullable with potential nulls, or unsupported encoding); caller should fall back to Arrow Pass 1.
    Unsupported,
}

/// Returns `true` when `(rg, leaf)` is a flat (`max_rep_level == 0`), at-most-optional
/// (`max_def_level <= 1`) numeric column whose physical Parquet type matches `data_type` and whose
/// row-group statistics do not already report nulls.
///
/// For optional columns without row-group `null_count` statistics (such as NYC TLC files written
/// without statistics), each data page's definition-level RLE header is checked in O(1) to confirm
/// zero nulls before using the fast path; any page with nulls falls back cleanly to `parquet-rs`.
pub(crate) fn can_fast_decode(rg: &RowGroupMetaData, leaf: usize, data_type: &DataType) -> bool {
    let col = rg.column(leaf);
    let descr = col.column_descr();
    if descr.max_rep_level() != 0 || descr.max_def_level() > 1 {
        return false;
    }
    if col.statistics().and_then(|s| s.null_count_opt()).is_some_and(|n| n > 0) {
        return false;
    }
    matches!(
        (data_type, descr.physical_type()),
        (
            DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::UInt8 | DataType::UInt16 | DataType::UInt32,
            PhysicalType::INT32
        ) | (DataType::Int64 | DataType::UInt64, PhysicalType::INT64)
            | (DataType::Float32, PhysicalType::FLOAT)
            | (DataType::Float64, PhysicalType::DOUBLE)
    )
}

/// Evaluates `program` (a single-column filter) over `leaf`'s dictionary page and scans the RLE
/// indices of its data pages directly.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_dict_filter_column<R: ChunkReader + 'static>(
    reader: Arc<R>,
    rg: &RowGroupMetaData,
    leaf: usize,
    data_type: &DataType,
    item: u32,
    program: &mut dyn Program,
    total_rows: usize,
    batch_rows: usize,
    need_values: bool,
) -> Result<FastFilterResult> {
    if !can_fast_decode(rg, leaf, data_type) {
        return Ok(FastFilterResult::Unsupported);
    }
    let col_meta = rg.column(leaf);
    let max_def_level = col_meta.column_descr().max_def_level();
    let mut pages =
        SerializedPageReader::new(reader, col_meta, total_rows, None).map_err(|e| Error::data(e.to_string()))?;

    let Some(first_page) = pages.get_next_page().map_err(|e| Error::data(e.to_string()))? else {
        return Ok(FastFilterResult::Matched {
            kept_rows: Vec::new(),
            values: need_values.then(|| empty_values(data_type)),
        });
    };
    let Page::DictionaryPage { buf, num_values, encoding, .. } = first_page else {
        return Ok(FastFilterResult::Unsupported);
    };
    if !matches!(encoding, Encoding::PLAIN | Encoding::PLAIN_DICTIONARY) {
        return Ok(FastFilterResult::Unsupported);
    }
    let Some(dict) = decode_plain_values(&buf, num_values as usize, data_type) else {
        return Ok(FastFilterResult::Unsupported);
    };
    let dict_len = dict.len();
    if dict_len == 0 {
        return Ok(FastFilterResult::Matched {
            kept_rows: Vec::new(),
            values: need_values.then(|| empty_values(data_type)),
        });
    }

    let dict_pass = eval_single_column_mask(item, &dict, program)?;
    if !dict_pass.contains(&1) {
        // Dictionary-page pruning: zero rows match in the entire row group without decompressing any data page!
        return Ok(FastFilterResult::Matched {
            kept_rows: Vec::new(),
            values: need_values.then(|| empty_values(data_type)),
        });
    }

    let max_kept =
        if total_rows > batch_rows { (total_rows / 2).min(MAX_BUFFERED_FILTER_ROWS) } else { MAX_BUFFERED_FILTER_ROWS };

    let mut kept_rows: Vec<u32> = Vec::new();
    let mut kept_dict_idx: Vec<u32> = Vec::new();
    let mut row_base = 0usize;

    while let Some(page) = pages.get_next_page().map_err(|e| Error::data(e.to_string()))? {
        let Some((values_buf, encoding, num_values)) = data_page_values(&page, max_def_level) else {
            return Ok(FastFilterResult::Unsupported);
        };
        if num_values == 0 {
            continue;
        }
        if !matches!(encoding, Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY) {
            return Ok(FastFilterResult::Unsupported);
        }
        let Some(mut rle) = FastRle::new(values_buf) else {
            return Ok(FastFilterResult::Unsupported);
        };
        let ok = if need_values {
            rle.filter_all_with_idx(
                num_values,
                row_base as u32,
                &dict_pass,
                &mut kept_rows,
                &mut kept_dict_idx,
                max_kept,
            )
        } else {
            rle.filter_all(num_values, row_base as u32, &dict_pass, &mut kept_rows, max_kept)
        };
        if !ok {
            return Ok(FastFilterResult::TooMany);
        }
        row_base += num_values;
        // Early high-selectivity check after at least one batch of rows.
        if total_rows > batch_rows && row_base >= batch_rows && kept_rows.len() * 10 > row_base * 7 {
            return Ok(FastFilterResult::TooMany);
        }
    }

    let values = if need_values { Some(gather_values(&dict, &kept_dict_idx)) } else { None };
    Ok(FastFilterResult::Matched { kept_rows, values })
}

/// Decodes `leaf` only at the sorted row indices `kept_rows` within row group `rg`.
///
/// Supports `RLE_DICTIONARY` / `PLAIN_DICTIONARY` (via O(1) bit-offset skipping) and `PLAIN`
/// (direct slice gather), including mixed dictionary + plain fallback pages. Returns `Ok(None)`
/// if the column is ineligible or encounters an unsupported page encoding.
pub(crate) fn try_gather_column<R: ChunkReader + 'static>(
    reader: Arc<R>,
    rg: &RowGroupMetaData,
    leaf: usize,
    data_type: &DataType,
    total_rows: usize,
    kept_rows: &[u32],
) -> Result<Option<Values<'static>>> {
    if kept_rows.is_empty() {
        return Ok(Some(empty_values(data_type)));
    }
    if !can_fast_decode(rg, leaf, data_type) {
        return Ok(None);
    }
    let col_meta = rg.column(leaf);
    let max_def_level = col_meta.column_descr().max_def_level();
    let mut pages =
        SerializedPageReader::new(reader, col_meta, total_rows, None).map_err(|e| Error::data(e.to_string()))?;

    let mut dict: Option<Values<'static>> = None;
    let vt = ValueType::from_arrow(data_type).expect("can_fast_decode verified numeric type");
    let mut out = Values::with_capacity(vt, kept_rows.len());
    let mut row_base = 0u32;
    let mut k_idx = 0usize;

    while k_idx < kept_rows.len() {
        let Some(page) = pages.get_next_page().map_err(|e| Error::data(e.to_string()))? else {
            return Ok(None);
        };
        if let Page::DictionaryPage { buf, num_values, encoding, .. } = page {
            if !matches!(encoding, Encoding::PLAIN | Encoding::PLAIN_DICTIONARY) {
                return Ok(None);
            }
            let Some(decoded) = decode_plain_values(&buf, num_values as usize, data_type) else {
                return Ok(None);
            };
            dict = Some(decoded);
            continue;
        }
        let Some((values_buf, encoding, num_values)) = data_page_values(&page, max_def_level) else {
            return Ok(None);
        };
        let page_end = row_base.saturating_add(num_values as u32);
        if kept_rows[k_idx] >= page_end {
            row_base = page_end;
            continue;
        }
        let start_k = k_idx;
        while k_idx < kept_rows.len() && kept_rows[k_idx] < page_end {
            k_idx += 1;
        }
        let page_kept = &kept_rows[start_k..k_idx];

        match encoding {
            Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY => {
                let Some(dict_vals) = dict.as_ref() else {
                    return Ok(None);
                };
                let Some(mut rle) = FastRle::new(values_buf) else {
                    return Ok(None);
                };
                if !gather_rle_dict(&mut rle, dict_vals, row_base, page_kept, &mut out) {
                    return Ok(None);
                }
            }
            Encoding::PLAIN => {
                if !gather_plain_page(values_buf, num_values, data_type, row_base, page_kept, &mut out) {
                    return Ok(None);
                }
            }
            _ => return Ok(None),
        }
        row_base = page_end;
    }

    if out.len() != kept_rows.len() {
        return Ok(None);
    }
    Ok(Some(out))
}

/// Evaluates a single-column `Program` over `values`, returning a `0`/`1` mask of length `values.len()`.
pub(crate) fn eval_single_column_mask(item: u32, values: &Values<'_>, program: &mut dyn Program) -> Result<Vec<u8>> {
    let len = values.len();
    let mut mask = vec![0u8; len];
    if len == 0 {
        return Ok(mask);
    }
    let col = Column::dense(values.slice(0..len), 1);
    let chunk = Chunk {
        item,
        block: 0,
        offset: Shape::zeros(1),
        shape: Shape::new(&[len as u32]),
        selected: None,
        columns: vec![col],
        extra: vec![],
    };
    program.run(&chunk, &mut |_, strip| {
        match strip.selected {
            Some(sel) => mask[strip.cells.clone()].copy_from_slice(sel),
            None => mask[strip.cells.clone()].fill(1),
        }
        Ok(())
    })?;
    Ok(mask)
}

/// Compacts `values` to only entries where `mask[i] != 0`.
pub(crate) fn compact_values(values: &Values<'_>, mask: &[u8], kept_count: usize) -> Values<'static> {
    macro_rules! filter_typed {
        ($($variant:ident),*) => {
            match values {
                $(Values::$variant(src) => {
                    let mut dst = Vec::with_capacity(kept_count);
                    for (&v, &k) in src.iter().zip(mask) {
                        if k != 0 {
                            dst.push(v);
                        }
                    }
                    Values::$variant(dst.into())
                })*
            }
        };
    }
    filter_typed!(Bool, Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64, Float32, Float64)
}

/// Extracts `(values_slice, encoding, num_values)` from a V1 or V2 data page, verifying that all
/// `num_values` entries are non-null (present). Returns `None` if any value is null.
fn data_page_values(page: &Page, max_def_level: i16) -> Option<(&[u8], Encoding, usize)> {
    match page {
        Page::DataPage { buf, num_values, encoding, def_level_encoding, .. } => {
            let num_values = *num_values as usize;
            if max_def_level == 0 {
                return Some((buf.as_ref(), *encoding, num_values));
            }
            if max_def_level != 1 || *def_level_encoding != Encoding::RLE || buf.len() < 4 {
                return None;
            }
            let def_len = u32::from_le_bytes(buf[..4].try_into().ok()?) as usize;
            if 4 + def_len > buf.len() {
                return None;
            }
            if !all_def_levels_present(&buf[4..4 + def_len], num_values) {
                return None;
            }
            Some((&buf[4 + def_len..], *encoding, num_values))
        }
        Page::DataPageV2 { buf, num_values, encoding, num_nulls, def_levels_byte_len, rep_levels_byte_len, .. } => {
            if *num_nulls != 0 || *rep_levels_byte_len != 0 {
                return None;
            }
            let def_len = *def_levels_byte_len as usize;
            if def_len > buf.len() {
                return None;
            }
            Some((&buf[def_len..], *encoding, *num_values as usize))
        }
        _ => None,
    }
}

/// Checks in O(1) for typical non-null pages whether a `bit_width = 1` Parquet RLE/bit-packing
/// definition-level stream encodes `1` (present) for all `num_values` entries.
fn all_def_levels_present(def_bytes: &[u8], mut remaining: usize) -> bool {
    let mut pos = 0usize;
    while remaining > 0 {
        let mut h = 0u64;
        let mut shift = 0u32;
        loop {
            if pos >= def_bytes.len() || shift >= 63 {
                return false;
            }
            let b = def_bytes[pos];
            pos += 1;
            h |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                break;
            }
            shift += 7;
        }
        if h & 1 == 0 {
            let count = (h >> 1) as usize;
            if pos >= def_bytes.len() {
                return false;
            }
            let val = def_bytes[pos];
            pos += 1;
            if val != 1 {
                return false;
            }
            remaining = remaining.saturating_sub(count);
        } else {
            let groups = (h >> 1) as usize;
            let Some(bits) = groups.checked_mul(8) else { return false };
            let check = remaining.min(bits);
            let full_bytes = check / 8;
            let rem_bits = check % 8;
            if pos + full_bytes + usize::from(rem_bits > 0) > def_bytes.len() {
                return false;
            }
            if def_bytes[pos..pos + full_bytes].iter().any(|&b| b != 0xff) {
                return false;
            }
            if rem_bits > 0 {
                let mask = (1u8 << rem_bits) - 1;
                if (def_bytes[pos + full_bytes] & mask) != mask {
                    return false;
                }
            }
            pos = (pos + groups).min(def_bytes.len());
            remaining -= check;
        }
    }
    true
}

fn empty_values(data_type: &DataType) -> Values<'static> {
    Values::with_capacity(ValueType::from_arrow(data_type).expect("numeric data_type"), 0)
}

/// Decodes a `PLAIN` buffer of `num_values` physical Parquet values into `Values<'static>`.
fn decode_plain_values(buf: &[u8], num_values: usize, data_type: &DataType) -> Option<Values<'static>> {
    match data_type {
        DataType::Int8 => decode_i32_cast(buf, num_values, |v| v as i8).map(|v| Values::Int8(v.into())),
        DataType::Int16 => decode_i32_cast(buf, num_values, |v| v as i16).map(|v| Values::Int16(v.into())),
        DataType::Int32 => decode_i32_cast(buf, num_values, |v| v).map(|v| Values::Int32(v.into())),
        DataType::UInt8 => decode_i32_cast(buf, num_values, |v| v as u8).map(|v| Values::UInt8(v.into())),
        DataType::UInt16 => decode_i32_cast(buf, num_values, |v| v as u16).map(|v| Values::UInt16(v.into())),
        DataType::UInt32 => decode_i32_cast(buf, num_values, |v| v as u32).map(|v| Values::UInt32(v.into())),
        DataType::Int64 => decode_i64_cast(buf, num_values, |v| v).map(|v| Values::Int64(v.into())),
        DataType::UInt64 => decode_i64_cast(buf, num_values, |v| v as u64).map(|v| Values::UInt64(v.into())),
        DataType::Float32 => {
            if buf.len() < num_values.checked_mul(4)? {
                return None;
            }
            let out: Vec<f32> =
                buf[..num_values * 4].as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
            Some(Values::Float32(out.into()))
        }
        DataType::Float64 => {
            if buf.len() < num_values.checked_mul(8)? {
                return None;
            }
            let out: Vec<f64> =
                buf[..num_values * 8].as_chunks::<8>().0.iter().map(|&c| f64::from_le_bytes(c)).collect();
            Some(Values::Float64(out.into()))
        }
        _ => None,
    }
}

fn decode_i32_cast<T>(buf: &[u8], num_values: usize, f: impl Fn(i32) -> T) -> Option<Vec<T>> {
    if buf.len() < num_values.checked_mul(4)? {
        return None;
    }
    Some(buf[..num_values * 4].as_chunks::<4>().0.iter().map(|&c| f(i32::from_le_bytes(c))).collect())
}

fn decode_i64_cast<T>(buf: &[u8], num_values: usize, f: impl Fn(i64) -> T) -> Option<Vec<T>> {
    if buf.len() < num_values.checked_mul(8)? {
        return None;
    }
    Some(buf[..num_values * 8].as_chunks::<8>().0.iter().map(|&c| f(i64::from_le_bytes(c))).collect())
}

/// Gathers `indices` from a dictionary `Values` into a new `Values<'static>`.
fn gather_values(dict: &Values<'_>, indices: &[u32]) -> Values<'static> {
    macro_rules! gather_typed {
        ($($variant:ident),*) => {
            match dict {
                $(Values::$variant(d) => {
                    let mut out = Vec::with_capacity(indices.len());
                    for &idx in indices {
                        out.push(d[idx as usize]);
                    }
                    Values::$variant(out.into())
                })*
            }
        };
    }
    gather_typed!(Bool, Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64, Float32, Float64)
}

/// Gathers kept row positions from an RLE dictionary data page into `out`.
fn gather_rle_dict(
    rle: &mut FastRle<'_>,
    dict: &Values<'_>,
    row_base: u32,
    page_kept: &[u32],
    out: &mut Values<'static>,
) -> bool {
    macro_rules! gather_typed {
        ($($variant:ident),*) => {
            match (dict, out) {
                $((Values::$variant(d), Values::$variant(dst)) => {
                    let dst = dst.to_mut();
                    let d_len = d.len();
                    let mut cursor = row_base;
                    for &target in page_kept {
                        let gap = (target - cursor) as usize;
                        if gap > 0 && !rle.skip(gap) {
                            return false;
                        }
                        let Some(idx) = rle.next_val() else {
                            return false;
                        };
                        let idx = idx as usize;
                        if idx >= d_len {
                            return false;
                        }
                        dst.push(d[idx]);
                        cursor = target + 1;
                    }
                    true
                })*
                _ => false,
            }
        };
    }
    gather_typed!(Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64, Float32, Float64)
}

/// Gathers kept row positions directly from a `PLAIN` data page into `out`.
fn gather_plain_page(
    buf: &[u8],
    num_values: usize,
    data_type: &DataType,
    row_base: u32,
    page_kept: &[u32],
    out: &mut Values<'static>,
) -> bool {
    let elem_bytes = match data_type {
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::Float32 => 4,
        DataType::Int64 | DataType::UInt64 | DataType::Float64 => 8,
        _ => return false,
    };
    if buf.len() < num_values.saturating_mul(elem_bytes) {
        return false;
    }
    match out {
        Values::Int8(dst) => {
            let dst = dst.to_mut();
            for &row in page_kept {
                let off = (row - row_base) as usize * 4;
                dst.push(i32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as i8);
            }
        }
        Values::Int16(dst) => {
            let dst = dst.to_mut();
            for &row in page_kept {
                let off = (row - row_base) as usize * 4;
                dst.push(i32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as i16);
            }
        }
        Values::Int32(dst) => {
            let dst = dst.to_mut();
            for &row in page_kept {
                let off = (row - row_base) as usize * 4;
                dst.push(i32::from_le_bytes(buf[off..off + 4].try_into().unwrap()));
            }
        }
        Values::UInt8(dst) => {
            let dst = dst.to_mut();
            for &row in page_kept {
                let off = (row - row_base) as usize * 4;
                dst.push(i32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as u8);
            }
        }
        Values::UInt16(dst) => {
            let dst = dst.to_mut();
            for &row in page_kept {
                let off = (row - row_base) as usize * 4;
                dst.push(i32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as u16);
            }
        }
        Values::UInt32(dst) => {
            let dst = dst.to_mut();
            for &row in page_kept {
                let off = (row - row_base) as usize * 4;
                dst.push(u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()));
            }
        }
        Values::Int64(dst) => {
            let dst = dst.to_mut();
            for &row in page_kept {
                let off = (row - row_base) as usize * 8;
                dst.push(i64::from_le_bytes(buf[off..off + 8].try_into().unwrap()));
            }
        }
        Values::UInt64(dst) => {
            let dst = dst.to_mut();
            for &row in page_kept {
                let off = (row - row_base) as usize * 8;
                dst.push(u64::from_le_bytes(buf[off..off + 8].try_into().unwrap()));
            }
        }
        Values::Float32(dst) => {
            let dst = dst.to_mut();
            for &row in page_kept {
                let off = (row - row_base) as usize * 4;
                dst.push(f32::from_le_bytes(buf[off..off + 4].try_into().unwrap()));
            }
        }
        Values::Float64(dst) => {
            let dst = dst.to_mut();
            for &row in page_kept {
                let off = (row - row_base) as usize * 8;
                dst.push(f64::from_le_bytes(buf[off..off + 8].try_into().unwrap()));
            }
        }
        Values::Bool(_) => return false,
    }
    true
}

/// Parquet RLE/bit-packing hybrid decoder supporting O(1) bit-offset skipping and tight dictionary
/// index filtering.
struct FastRle<'a> {
    data: &'a [u8],
    pos: usize,
    bit_width: u8,
    mask: u32,
    rle_left: usize,
    rle_val: u32,
    bp_left: usize,
    bp_bit_pos: usize,
}

impl<'a> FastRle<'a> {
    fn new(buf: &'a [u8]) -> Option<Self> {
        let &bit_width = buf.first()?;
        if bit_width > 32 {
            return None;
        }
        Some(Self {
            data: &buf[1..],
            pos: 0,
            bit_width,
            mask: if bit_width == 32 { u32::MAX } else { (1u32 << bit_width) - 1 },
            rle_left: 0,
            rle_val: 0,
            bp_left: 0,
            bp_bit_pos: 0,
        })
    }

    #[inline]
    fn reload(&mut self) -> bool {
        if self.pos >= self.data.len() {
            return false;
        }
        let mut h = 0u64;
        let mut shift = 0u32;
        loop {
            if self.pos >= self.data.len() || shift >= 63 {
                return false;
            }
            let b = self.data[self.pos];
            self.pos += 1;
            h |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                break;
            }
            shift += 7;
        }
        if h & 1 == 0 {
            self.rle_left = (h >> 1) as usize;
            let nbytes = (self.bit_width as usize).div_ceil(8);
            if self.pos + nbytes > self.data.len() {
                return false;
            }
            let mut v = 0u32;
            for i in 0..nbytes {
                v |= (self.data[self.pos + i] as u32) << (i * 8);
            }
            self.pos += nbytes;
            self.rle_val = v;
        } else {
            let groups = (h >> 1) as usize;
            let Some(count) = groups.checked_mul(8) else { return false };
            let bytes_needed = count.saturating_mul(self.bit_width as usize).div_ceil(8);
            self.bp_bit_pos = self.pos * 8;
            // Some writers truncate trailing padding bytes in the final bit-packed group; clamp cleanly.
            self.bp_left = count;
            self.pos = (self.pos + bytes_needed).min(self.data.len());
        }
        true
    }

    #[inline]
    fn skip(&mut self, mut n: usize) -> bool {
        while n > 0 {
            if self.rle_left > 0 {
                let take = n.min(self.rle_left);
                self.rle_left -= take;
                n -= take;
            } else if self.bp_left > 0 {
                let take = n.min(self.bp_left);
                self.bp_bit_pos += take * self.bit_width as usize;
                self.bp_left -= take;
                n -= take;
            } else if !self.reload() {
                return false;
            }
        }
        true
    }

    #[inline]
    fn next_val(&mut self) -> Option<u32> {
        loop {
            if self.rle_left > 0 {
                self.rle_left -= 1;
                return Some(self.rle_val);
            } else if self.bp_left > 0 {
                let bw = self.bit_width as usize;
                self.bp_left -= 1;
                if bw == 0 {
                    return Some(0);
                }
                let byte_idx = self.bp_bit_pos >> 3;
                let bit_off = self.bp_bit_pos & 7;
                if byte_idx >= self.data.len() {
                    return None;
                }
                let word = read_le_u64(self.data, byte_idx);
                self.bp_bit_pos += bw;
                return Some(((word >> bit_off) as u32) & self.mask);
            } else if !self.reload() {
                return None;
            }
        }
    }

    /// Scans `num_values` RLE indices, pushing matching row positions into `out_rows`.
    /// Returns `false` if `out_rows.len() > max_kept` (early bailout).
    fn filter_all(
        &mut self,
        mut num_values: usize,
        row_base: u32,
        dict_pass: &[u8],
        out_rows: &mut Vec<u32>,
        max_kept: usize,
    ) -> bool {
        let mut row = row_base;
        let bw = self.bit_width as usize;
        let mask = self.mask;
        let pass_len = dict_pass.len();
        while num_values > 0 {
            if self.rle_left > 0 {
                let take = num_values.min(self.rle_left);
                self.rle_left -= take;
                if (self.rle_val as usize) < pass_len && dict_pass[self.rle_val as usize] != 0 {
                    if out_rows.len() + take > max_kept {
                        return false;
                    }
                    out_rows.extend(row..row + take as u32);
                }
                row += take as u32;
                num_values -= take;
            } else if self.bp_left > 0 {
                let take = num_values.min(self.bp_left);
                self.bp_left -= take;
                if bw == 0 {
                    if !dict_pass.is_empty() && dict_pass[0] != 0 {
                        if out_rows.len() + take > max_kept {
                            return false;
                        }
                        out_rows.extend(row..row + take as u32);
                    }
                    row += take as u32;
                    num_values -= take;
                    continue;
                }
                let mut bit_pos = self.bp_bit_pos;
                let data = self.data;
                let safe_limit = data.len().saturating_sub(8);
                for k in 0..take {
                    let byte_idx = bit_pos >> 3;
                    let bit_off = bit_pos & 7;
                    let word = if byte_idx <= safe_limit {
                        u64::from_le_bytes(data[byte_idx..byte_idx + 8].try_into().unwrap())
                    } else {
                        read_le_u64(data, byte_idx)
                    };
                    let idx = ((word >> bit_off) as u32 & mask) as usize;
                    if idx < pass_len && dict_pass[idx] != 0 {
                        out_rows.push(row + k as u32);
                    }
                    bit_pos += bw;
                }
                self.bp_bit_pos = bit_pos;
                if out_rows.len() > max_kept {
                    return false;
                }
                row += take as u32;
                num_values -= take;
            } else if !self.reload() {
                break;
            }
        }
        true
    }

    /// Like [`Self::filter_all`], also recording the matching dictionary indices in `out_idx`.
    fn filter_all_with_idx(
        &mut self,
        mut num_values: usize,
        row_base: u32,
        dict_pass: &[u8],
        out_rows: &mut Vec<u32>,
        out_idx: &mut Vec<u32>,
        max_kept: usize,
    ) -> bool {
        let mut row = row_base;
        let bw = self.bit_width as usize;
        let mask = self.mask;
        let pass_len = dict_pass.len();
        while num_values > 0 {
            if self.rle_left > 0 {
                let take = num_values.min(self.rle_left);
                self.rle_left -= take;
                if (self.rle_val as usize) < pass_len && dict_pass[self.rle_val as usize] != 0 {
                    if out_rows.len() + take > max_kept {
                        return false;
                    }
                    out_rows.extend(row..row + take as u32);
                    out_idx.resize(out_idx.len() + take, self.rle_val);
                }
                row += take as u32;
                num_values -= take;
            } else if self.bp_left > 0 {
                let take = num_values.min(self.bp_left);
                self.bp_left -= take;
                if bw == 0 {
                    if !dict_pass.is_empty() && dict_pass[0] != 0 {
                        if out_rows.len() + take > max_kept {
                            return false;
                        }
                        out_rows.extend(row..row + take as u32);
                        out_idx.resize(out_idx.len() + take, 0);
                    }
                    row += take as u32;
                    num_values -= take;
                    continue;
                }
                let mut bit_pos = self.bp_bit_pos;
                let data = self.data;
                let safe_limit = data.len().saturating_sub(8);
                for k in 0..take {
                    let byte_idx = bit_pos >> 3;
                    let bit_off = bit_pos & 7;
                    let word = if byte_idx <= safe_limit {
                        u64::from_le_bytes(data[byte_idx..byte_idx + 8].try_into().unwrap())
                    } else {
                        read_le_u64(data, byte_idx)
                    };
                    let idx = (word >> bit_off) as u32 & mask;
                    if (idx as usize) < pass_len && dict_pass[idx as usize] != 0 {
                        out_rows.push(row + k as u32);
                        out_idx.push(idx);
                    }
                    bit_pos += bw;
                }
                self.bp_bit_pos = bit_pos;
                if out_rows.len() > max_kept {
                    return false;
                }
                row += take as u32;
                num_values -= take;
            } else if !self.reload() {
                break;
            }
        }
        true
    }
}

#[inline]
fn read_le_u64(data: &[u8], byte_idx: usize) -> u64 {
    if byte_idx + 8 <= data.len() {
        u64::from_le_bytes(data[byte_idx..byte_idx + 8].try_into().unwrap())
    } else {
        let mut tmp = [0u8; 8];
        let avail = data.len().saturating_sub(byte_idx).min(8);
        tmp[..avail].copy_from_slice(&data[byte_idx..byte_idx + avail]);
        u64::from_le_bytes(tmp)
    }
}
