//! Encode, post-aggregation transform, and sink-write stage operators.

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, RecordBatch, UInt32Array};
use arrow::compute::take;
use arrow::datatypes::DataType;
use nautilus_core::physical::{PostColumn, PostTransform};
use nautilus_core::telemetry::Tier;
use nautilus_core::{
    Chunk, Column, Encoded, Encoder, Error, Lease, Operator, Out, Payload, Program, Rank, Result, ResultData,
    ResultPart, Shape, Sink, To, Values,
};

use crate::scan::append_filtered;
use crate::unexpected;

/// Compiled post-aggregation `filter` and/or `select` applied to finished `ResultPart`s before encoding.
pub(crate) struct CompiledPost {
    spec: Arc<PostTransform>,
    program: Box<dyn Program>,
}

impl CompiledPost {
    pub(crate) fn new(spec: &Arc<PostTransform>) -> Result<Self> {
        let cols: Vec<_> = spec.inputs.iter().map(|(name, vt, _)| (name.clone(), *vt)).collect();
        let program = nautilus_expr::compile(&cols, std::slice::from_ref(&spec.expressions))?;
        Ok(CompiledPost { spec: spec.clone(), program })
    }

    fn apply(&mut self, part: ResultPart) -> Result<Option<ResultPart>> {
        let ResultPart { data, lease } = part;
        match data {
            ResultData::Table(batch) => {
                if batch.num_rows() == 0 {
                    return Ok(None);
                }
                let in_cols: Vec<Column<'_>> = self
                    .spec
                    .inputs
                    .iter()
                    .map(|(_, _, idx)| arrow_to_column(batch.column(*idx)))
                    .collect::<Result<_>>()?;
                let chunk = Chunk {
                    item: 0,
                    block: 0,
                    offset: Shape::zeros(1),
                    shape: Shape::new(&[batch.num_rows() as u32]),
                    selected: None,
                    columns: in_cols,
                    extra: vec![],
                };
                let mut kept: Option<Vec<u32>> = None;
                let mut computed: Vec<(Values<'static>, Option<Vec<u8>>)> = vec![];
                self.program.run(&chunk, &mut |_, strip| {
                    if computed.is_empty() && !strip.columns.is_empty() {
                        computed = strip
                            .columns
                            .iter()
                            .map(|c| (Values::with_capacity(c.values.value_type(), 0), None))
                            .collect();
                    }
                    for ((dst_vals, dst_valid), src) in computed.iter_mut().zip(strip.columns) {
                        append_filtered(dst_vals, dst_valid, src, strip.selected);
                    }
                    if let Some(sel) = strip.selected {
                        let list = kept.get_or_insert_with(Vec::new);
                        for (i, &k) in sel.iter().enumerate() {
                            if k != 0 {
                                list.push((strip.cells.start + i) as u32);
                            }
                        }
                    }
                    Ok(())
                })?;
                if let Some(list) = &kept
                    && list.is_empty()
                {
                    return Ok(None);
                }
                let kept_idx = kept.map(UInt32Array::from);
                let computed_arrays: Vec<ArrayRef> =
                    computed.into_iter().map(|(vals, valid)| vals.into_arrow(valid.as_deref())).collect();
                let mut out_arrays = Vec::with_capacity(self.spec.columns.len());
                for col in &self.spec.columns {
                    match col {
                        PostColumn::Input(idx) => {
                            let arr = batch.column(*idx);
                            match &kept_idx {
                                Some(idx) => out_arrays.push(take(arr, idx, None)?),
                                None => out_arrays.push(arr.clone()),
                            }
                        }
                        PostColumn::Computed(cidx) => out_arrays.push(computed_arrays[*cidx].clone()),
                    }
                }
                let schema = self
                    .spec
                    .table_schema
                    .as_ref()
                    .ok_or_else(|| Error::internal("post transform on table lacks output schema"))?;
                let out_batch = RecordBatch::try_new(schema.clone(), out_arrays)?;
                Ok(Some(ResultPart { data: ResultData::Table(out_batch), lease }))
            }
            ResultData::Block { group, block, shape, columns } => {
                let total_cells = shape.cells();
                let in_cols: Vec<Column<'_>> =
                    self.spec.inputs.iter().map(|(_, _, idx)| columns[*idx].slice(0..total_cells)).collect();
                let chunk = Chunk {
                    item: 0,
                    block,
                    offset: Shape::zeros(shape.len()),
                    shape,
                    selected: None,
                    columns: in_cols,
                    extra: vec![],
                };
                let mut computed: Vec<(Values<'static>, Option<Vec<u8>>)> = vec![];
                let mut filled = 0usize;
                self.program.run(&chunk, &mut |_, strip| {
                    if computed.is_empty() && !strip.columns.is_empty() {
                        computed = strip
                            .columns
                            .iter()
                            .map(|c| (Values::with_capacity(c.values.value_type(), total_cells), None))
                            .collect();
                    }
                    let len = strip.cells.len();
                    for ((dst_vals, dst_valid), src) in computed.iter_mut().zip(strip.columns) {
                        dst_vals.extend(&src.values);
                        match (src.valid.as_deref(), strip.selected) {
                            (None, None) => {
                                if let Some(mask) = dst_valid {
                                    mask.resize(mask.len() + len, 1);
                                }
                            }
                            (Some(v), None) => {
                                let mask = dst_valid.get_or_insert_with(|| vec![1; filled]);
                                mask.extend_from_slice(v);
                            }
                            (None, Some(sel)) => {
                                let mask = dst_valid.get_or_insert_with(|| vec![1; filled]);
                                mask.extend_from_slice(sel);
                            }
                            (Some(v), Some(sel)) => {
                                let mask = dst_valid.get_or_insert_with(|| vec![1; filled]);
                                mask.extend(v.iter().zip(sel).map(|(a, b)| a & b));
                            }
                        }
                    }
                    filled += len;
                    Ok(())
                })?;
                let dims = shape.len();
                let mut out_cols = Vec::with_capacity(self.spec.columns.len());
                let mut computed_slots: Vec<Option<(Values<'static>, Option<Vec<u8>>)>> =
                    computed.into_iter().map(Some).collect();
                for col in &self.spec.columns {
                    match col {
                        PostColumn::Input(idx) => out_cols.push(columns[*idx].clone()),
                        PostColumn::Computed(cidx) => {
                            let (vals, valid) = computed_slots[*cidx]
                                .take()
                                .ok_or_else(|| Error::internal("duplicate post computed column"))?;
                            out_cols.push(Column { valid: valid.map(Into::into), ..Column::dense(vals, dims) });
                        }
                    }
                }
                Ok(Some(ResultPart { data: ResultData::Block { group, block, shape, columns: out_cols }, lease }))
            }
        }
    }
}

fn arrow_to_column(array: &ArrayRef) -> Result<Column<'_>> {
    macro_rules! borrow {
        ($($arrow:ident $variant:ident),*) => {
            match array.data_type() {
                $(DataType::$variant => Values::$variant(
                    array.as_primitive::<arrow::datatypes::$arrow>().values()[..].into()
                ),)*
                DataType::Boolean => {
                    Values::Bool(array.as_boolean().values().iter().map(|v| v as u8).collect::<Vec<_>>().into())
                }
                other => return Err(Error::unsupported(format!("post-aggregation expression over {other}"))),
            }
        };
    }
    let values = borrow!(
        Int8Type Int8, Int16Type Int16, Int32Type Int32, Int64Type Int64, UInt8Type UInt8, UInt16Type UInt16,
        UInt32Type UInt32, UInt64Type UInt64, Float32Type Float32, Float64Type Float64
    );
    let nulls = array.nulls().filter(|nulls| nulls.null_count() > 0);
    let valid = nulls.map(|nulls| nulls.iter().map(|valid| valid as u8).collect::<Vec<_>>().into());
    Ok(Column { valid, ..Column::dense(values, 1) })
}

/// Encoder on the process that owns the sinks: compresses local results and stores parts encoded by other processes.
pub(crate) struct LocalEncode {
    pub(crate) encoders: Vec<Box<dyn Encoder>>,
    pub(crate) posts: Vec<Option<CompiledPost>>,
    pub(crate) sink_stage: usize,
}

impl Operator for LocalEncode {
    fn on_data(&mut self, output: usize, payload: Payload, out: &dyn Out) -> Result<()> {
        // The number may come from another process.
        let Some(encoder) = self.encoders.get_mut(output) else {
            return Err(Error::internal(format!("the encode stage got a part of output {output}, which has none")));
        };
        let encoded = match payload {
            Payload::Result(mut part) => {
                if let Some(post) = self.posts.get_mut(output).and_then(Option::as_mut) {
                    let Some(transformed) = post.apply(part)? else { return Ok(()) };
                    part = transformed;
                }
                encoder.encode(part)?
            }
            // What a process without sinks has compressed (post-transform already ran before encoding).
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
    pub(crate) posts: Vec<Option<CompiledPost>>,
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
        if let Some(post) = self.posts.get_mut(output).and_then(Option::as_mut) {
            let Some(transformed) = post.apply(part)? else {
                drop(lease);
                return Ok(());
            };
            part = transformed;
        }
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
