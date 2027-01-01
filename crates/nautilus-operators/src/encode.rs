//! Encode and sink-write stage operators.

use arrow::array::RecordBatch;
use nautilus_core::telemetry::Tier;
use nautilus_core::{Encoded, Encoder, Error, Lease, Operator, Out, Payload, Rank, Result, Sink, To};

use crate::unexpected;

/// Encoder on the process that owns the sinks: compresses local results and stores parts encoded by other processes.
pub(crate) struct LocalEncode {
    pub(crate) encoders: Vec<Box<dyn Encoder>>,
    pub(crate) sink_stage: usize,
}

impl Operator for LocalEncode {
    fn on_data(&mut self, output: usize, payload: Payload, out: &dyn Out) -> Result<()> {
        // The number may come from another process.
        let Some(encoder) = self.encoders.get_mut(output) else {
            return Err(Error::internal(format!("the encode stage got a part of output {output}, which has none")));
        };
        let encoded = match payload {
            Payload::Result(part) => encoder.encode(part)?,
            // What a process without sinks has compressed.
            Payload::Encoded(part) => encoder.store(part)?,
            _ => return Err(unexpected("encode")),
        };
        out.send(To::Instance { stage: self.sink_stage, instance: output }, output, Payload::Encoded(encoded))
    }

    fn on_advance(&mut self, _: Rank, _: &dyn Out) -> Result<()> {
        Ok(())
    }
}

/// Encoder on a worker process without sinks: compresses results and sends them to process 0's encode stage.
pub(crate) struct RemoteEncode {
    pub(crate) encoders: Vec<Box<dyn Encoder>>,
    pub(crate) encode_stage: usize,
}

impl Operator for RemoteEncode {
    fn on_data(&mut self, output: usize, payload: Payload, out: &dyn Out) -> Result<()> {
        let Some(encoder) = self.encoders.get_mut(output) else {
            return Err(Error::internal(format!("the encode stage got a part of output {output}, which has none")));
        };
        let Payload::Result(mut part) = payload else { return Err(unexpected("encode")) };
        // The encoder drops the lease of the part it gets. Keep it until process 0 takes in the payload, unless the
        // encoder already wrote the chunks directly to a shared blob store and returns only a small receipt.
        let lease = std::mem::replace(&mut part.lease, Lease::none());
        let encoded = encoder.encode(part)?;
        let lease = if matches!(encoded, Encoded::Written { .. }) {
            drop(lease);
            Lease::none()
        } else {
            lease
        };
        out.send_away(0, To::Any { stage: self.encode_stage }, output, Payload::Encoded(encoded), lease)
    }

    fn on_advance(&mut self, _: Rank, _: &dyn Out) -> Result<()> {
        Ok(())
    }
}

/// Hands parts to the sink and commits it at the last mark.
pub(crate) struct Write {
    pub(crate) output: usize,
    pub(crate) name: String,
    pub(crate) sink: Box<dyn Sink>,
    /// For a table until its first part arrives. It carries the columns of a result without rows to the sink.
    pub(crate) no_rows: Option<RecordBatch>,
    pub(crate) end: Rank,
    /// What the encoders and the sink have written so far.
    pub(crate) rows: u64,
    pub(crate) bytes: u64,
}

impl Write {
    /// Adds a part and what it brings, and what the sink has written because of `work`.
    fn count(
        &mut self,
        rows: u64,
        encoded: u64,
        out: &dyn Out,
        work: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        let before = self.sink.bytes_written();
        work(self)?;
        let bytes = encoded + self.sink.bytes_written() - before;
        self.rows += rows;
        self.bytes += bytes;
        if let Some(recorder) = out.recorder() {
            recorder.outputs[self.output].rows_written.add(rows);
            recorder.outputs[self.output].bytes_written.add(bytes);
        }
        Ok(())
    }
}

impl Operator for Write {
    fn on_data(&mut self, _: usize, payload: Payload, out: &dyn Out) -> Result<()> {
        let rows = payload.rows();
        let Payload::Encoded(part) = payload else { return Err(unexpected("sink")) };
        self.no_rows = None;
        let encoded = if let Encoded::Written { bytes, .. } = &part { *bytes } else { 0 };
        self.count(rows, encoded, out, |of| of.sink.add(part))
    }

    fn on_advance(&mut self, mark: Rank, out: &dyn Out) -> Result<()> {
        if mark < self.end {
            return Ok(());
        }
        self.count(0, 0, out, |of| {
            if let Some(no_rows) = of.no_rows.take() {
                of.sink.add(Encoded::Table(no_rows))?;
            }
            if let Some(table) = of.sink.commit()? {
                out.publish(of.output, table);
            }
            Ok(())
        })?;
        if let Some(recorder) = out.recorder() {
            recorder.event(Tier::Counters, "output.committed", || {
                vec![
                    ("output", self.output.into()),
                    ("name", (*self.name).into()),
                    ("rows", self.rows.into()),
                    ("bytes", self.bytes.into()),
                ]
            });
        }
        Ok(())
    }
}
