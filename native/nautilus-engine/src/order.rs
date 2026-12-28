//! The order of the splits, and what follows from it: which split is the last of a group.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, UInt32Array};
use arrow::compute::{cast, take};
use arrow::datatypes::DataType;
use nautilus_core::physical::NEVER;
use nautilus_core::{BlockGrid, Error, Rank, Result, Split};

/// The keys that are constant within a split, as one number per item.
pub struct Groups {
    /// One per item.
    pub of_item: Arc<[u32]>,
    /// The keys with one value per group.
    pub keys: Vec<(String, ArrayRef)>,
    /// Number of groups.
    pub count: u32,
}

/// Numbers the distinct rows of `keys`, which have one value per item, in the order in which they first appear.
pub fn groups(keys: &[(String, ArrayRef)], items: usize) -> Result<Groups> {
    let text = |(name, values): &(String, ArrayRef)| {
        if values.null_count() > 0 {
            return Err(Error::unsupported(format!("missing values in the key {name}")));
        }
        Ok(cast(values, &DataType::Utf8)?)
    };
    let text = keys.iter().map(text).collect::<Result<Vec<_>>>()?;
    let (mut numbers, mut firsts, mut of_item) = (HashMap::new(), vec![], vec![]);
    for item in 0..items {
        let row: Vec<&str> = text.iter().map(|values| values.as_string::<i32>().value(item)).collect();
        of_item.push(*numbers.entry(row).or_insert_with(|| {
            firsts.push(item as u32);
            firsts.len() as u32 - 1
        }));
    }
    let count = firsts.len() as u32;
    let firsts = UInt32Array::from(firsts);
    let keys = keys.iter().map(|(name, values)| Ok((name.clone(), take(values, &firsts, None)?)));
    Ok(Groups { of_item: of_item.into(), keys: keys.collect::<Result<_>>()?, count })
}

/// Joins the blocks of an item that follow each other along the last dimension to one split, so that their bytes,
/// which lie next to each other, are one request.
pub fn join_rows(splits: Vec<Split>, grid: &BlockGrid) -> Vec<Split> {
    let mut joined: Vec<Split> = vec![];
    for split in splits {
        let row = |split: &Split, at: usize| {
            let place = grid.place(split.item, split.blocks[at]);
            (split.item, place[..place.len() - 1].to_vec())
        };
        match joined.last_mut() {
            Some(last)
                if row(last, 0) == row(&split, 0) && last.blocks.last().is_some_and(|b| b + 1 == split.blocks[0]) =>
            {
                last.blocks.extend(split.blocks);
                last.reads.extend(split.reads);
                last.decoded_bytes += split.decoded_bytes;
            }
            _ => joined.push(split),
        }
    }
    joined
}

/// The closing rank of each group, over all blocks.
pub fn closes(splits: &[Split], of_item: &[u32], groups: u32) -> Arc<[Rank]> {
    let mut closes = vec![NEVER; groups as usize];
    for (rank, split) in splits.iter().enumerate() {
        closes[of_item[split.item as usize] as usize] = rank as Rank + 1;
    }
    closes.into()
}

/// The closing rank of each group in each block.
pub fn closes_by_block(splits: &[Split], of_item: &[u32], groups: u32, blocks: u32) -> Vec<Arc<[Rank]>> {
    let mut closes = vec![vec![NEVER; groups as usize]; blocks as usize];
    for (rank, split) in splits.iter().enumerate() {
        for &block in &split.blocks {
            closes[block as usize][of_item[split.item as usize] as usize] = rank as Rank + 1;
        }
    }
    closes.into_iter().map(Into::into).collect()
}
