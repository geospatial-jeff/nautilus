//! The sink of `collect`: keeps the tables and returns them as one.

use arrow::array::RecordBatch;
use arrow::compute::concat_batches;
use arrow::datatypes::SchemaRef;
use nautilus_core::{Encoded, Encoder, Error, Result, ResultData, ResultPart, Sink};

/// Returns the rows to the caller. Only small results can take this way: nothing but the machine bounds them.
#[derive(Debug)]
pub struct Collect {
    schema: SchemaRef,
    parts: Vec<RecordBatch>,
}

impl Collect {
    /// A table with these columns, which all parts must have.
    pub fn new(schema: SchemaRef) -> Collect {
        Collect { schema, parts: vec![] }
    }
}

impl Sink for Collect {
    fn open(&mut self) -> Result<()> {
        Ok(())
    }
    fn encoder(&self) -> Result<Box<dyn Encoder>> {
        Ok(Box::new(Rows))
    }
    fn encoder_elsewhere(&self) -> Result<Box<dyn Encoder>> {
        // Rows are not compressed here, so another process sends them as they are.
        Ok(Box::new(Rows))
    }
    fn encoder_bytes(&self) -> u64 {
        0
    }
    fn add(&mut self, part: Encoded) -> Result<()> {
        let Encoded::Table(table) = part else { return Err(Error::internal("collect got a written part")) };
        self.parts.push(table);
        Ok(())
    }
    fn commit(&mut self) -> Result<Option<RecordBatch>> {
        Ok(Some(concat_batches(&self.schema, &self.parts)?))
    }
}

struct Rows;

impl Encoder for Rows {
    fn encode(&mut self, part: ResultPart) -> Result<Encoded> {
        match part.data {
            ResultData::Table(table) => Ok(Encoded::Table(table)),
            ResultData::Block { .. } => Err(Error::unsupported("collecting one value per cell; write it as Zarr")),
            ResultData::Tables(_) => Err(Error::internal("an encoder got a table that is not made")),
        }
    }
}
