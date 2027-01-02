//! The frames of a connection, and the bytes of what crosses in them.
//!
//! A frame is a header of [`HEADER`] bytes, a *head* that describes it, and a *body*. The body holds what is large and
//! crosses as it lies in memory: the cells of a state, the objects of a compressed part, the Arrow stream of a table,
//! the attachment of a control. The header gives the length of both, so whoever reads can decide whether it has room
//! for a body before it reads it, and can read the cells of a state straight into the arrays that will hold them.
//!
//! What must not be broken here:
//!
//! - **A head is checked against the length of its body before the body is read.** The sizes that a head names decide
//!   what is allocated for the body, so a head that is cut short or does not add up is an error, never a panic.
//! - **A count on the wire sizes no allocation.** Entries are read one by one from bytes that have arrived, so a count
//!   that is not true runs out of bytes and takes no memory.
//! - **Numbers are little-endian, and cells are the memory of `Values`,** which `nautilus-core` builds for
//!   little-endian machines only.
//! - **The format has no version.** Both ends of a connection have to be the same build. Whoever uses this crate
//!   compares the versions in a control before it sends a payload; a control is a text and an attachment in every
//!   build. A frame of the kind `Idle` also crosses before the versions are compared, so it has to stay what it is
//!   in every build too.

use std::io;
use std::sync::Arc;

use arrow::array::RecordBatch;
use arrow::compute::concat_batches;
use arrow::datatypes::{Field, Schema};
use arrow::ipc::reader::StreamReader;
use arrow::ipc::writer::StreamWriter;
use bytes::Bytes;
use nautilus_core::physical::Labels;
use nautilus_core::plan::Constant;
use nautilus_core::{BlockId, Encoded, Error, ErrorKind, Lease, Payload, Result, State, To, ValueType, Values};
use tokio::io::{AsyncRead, AsyncReadExt};

use crate::auth;

/// What the engine says to another process outside the data path.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Control {
    /// JSON that only the engine reads.
    pub text: String,
    /// An attachment that this crate does not look into, such as the constants of a job.
    pub bytes: Bytes,
}

/// Bytes of a header: the kind, then the number of the frame and the lengths of its head and its body as `u64`.
pub(crate) const HEADER: usize = 25;

/// The longest head for `Control` and `Payload` frames (256 MiB).
const LONGEST_HEAD: u64 = 256 << 20;
/// The longest head for a `Failed` error message (64 KiB).
const LONGEST_FAILED_HEAD: u64 = 64 << 10;
/// The longest body for a `Control` attachment such as plan constants (512 MiB).
const LONGEST_CONTROL_BODY: u64 = 512 << 20;

/// What a frame is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// A [`Control`]: the head is its text, the body its attachment.
    Control,
    /// A payload for an instance. Its number counts the payloads of this direction of the connection.
    Payload,
    /// The receiver has taken in the payload with this number.
    Taken,
    /// The sender has sent all its parts.
    Closed,
    /// The sender has sent everything.
    Done,
    /// The run has failed in the sender. The head is the code of the error's kind and its message.
    Failed,
    /// The outputs are complete.
    End,
    /// Nothing. A sender writes it when it has had nothing else to write for a while, so that bytes arrive from a
    /// process that is there (`link`), and whoever reads it drops it.
    Idle,
}

impl Kind {
    fn code(self) -> u8 {
        match self {
            Kind::Control => 1,
            Kind::Payload => 2,
            Kind::Taken => 3,
            Kind::Closed => 4,
            Kind::Done => 5,
            Kind::Failed => 6,
            Kind::End => 7,
            Kind::Idle => 8,
        }
    }

    fn of(code: u8) -> Option<Kind> {
        match code {
            1 => Some(Kind::Control),
            2 => Some(Kind::Payload),
            3 => Some(Kind::Taken),
            4 => Some(Kind::Closed),
            5 => Some(Kind::Done),
            6 => Some(Kind::Failed),
            7 => Some(Kind::End),
            8 => Some(Kind::Idle),
            _ => None,
        }
    }
}

/// The first bytes of a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Header {
    pub(crate) kind: Kind,
    /// The number of a payload, in a [`Kind::Payload`] and in the [`Kind::Taken`] that answers it; otherwise 0.
    pub(crate) seq: u64,
    /// Bytes of the head.
    pub(crate) head: u64,
    /// Bytes of the body.
    pub(crate) body: u64,
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    let mut number = [0; 8];
    number.copy_from_slice(&bytes[at..at + 8]);
    u64::from_le_bytes(number)
}

impl Header {
    fn encode(&self) -> [u8; HEADER] {
        let mut bytes = [0; HEADER];
        bytes[0] = self.kind.code();
        bytes[1..9].copy_from_slice(&self.seq.to_le_bytes());
        bytes[9..17].copy_from_slice(&self.head.to_le_bytes());
        bytes[17..25].copy_from_slice(&self.body.to_le_bytes());
        bytes
    }

    /// Refuses what no frame begins with: a kind that does not exist, a head that is too long, and a head or a body
    /// in a frame whose kind has none.
    pub(crate) fn decode(bytes: &[u8; HEADER]) -> Result<Header> {
        let Some(kind) = Kind::of(bytes[0]) else {
            // What a listener with a cluster secret sends first. A caller without one reads it as a frame.
            if bytes.starts_with(auth::MAGIC) {
                return Err(Error::invalid(
                    "the other side expects the handshake of the cluster secret, and this side has none \
                     (NAUTILUS_CLUSTER_SECRET)",
                ));
            }
            return Err(Error::internal(format!("no frame begins with the byte {}", bytes[0])));
        };
        let header = Header { kind, seq: u64_at(bytes, 1), head: u64_at(bytes, 9), body: u64_at(bytes, 17) };
        let has_head = matches!(kind, Kind::Control | Kind::Payload | Kind::Failed);
        let has_body = matches!(kind, Kind::Control | Kind::Payload);
        let max_head = if kind == Kind::Failed { LONGEST_FAILED_HEAD } else { LONGEST_HEAD };
        let body_ok = kind != Kind::Control || header.body <= LONGEST_CONTROL_BODY;
        let fits = header.head <= max_head && body_ok && header.head.checked_add(header.body).is_some();
        if !fits || (!has_head && header.head > 0) || (!has_body && header.body > 0) {
            return Err(Error::internal(format!(
                "a frame of kind {kind:?} says that its head has {} bytes and its body {}",
                header.head, header.body
            )));
        }
        Ok(header)
    }

    /// Bytes of the whole frame.
    pub(crate) fn bytes(&self) -> u64 {
        HEADER as u64 + self.head + self.body
    }
}

/// The header of the next frame as it was read, or `None` if the connection was closed between two frames. Under
/// TLS that is only an end which the other side announced with the closing message of TLS. An end without it, of a
/// connection that the other side dropped or that was cut, is an error with a text of its own, and not the
/// `UnexpectedEof` of a frame that is cut short.
pub(crate) async fn read_header<R: AsyncRead + Unpin>(reader: &mut R) -> io::Result<Option<[u8; HEADER]>> {
    let mut header = [0; HEADER];
    match reader.read(&mut header[..1]).await {
        Ok(0) => return Ok(None),
        Ok(_) => {}
        // A connection without TLS ends with a read of no byte and never with this kind, so it is rustls that says
        // it here, of an end that was not announced.
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
            let unsaid = "it was closed without the closing message of TLS";
            return Err(io::Error::new(io::ErrorKind::ConnectionAborted, unsaid));
        }
        Err(error) => return Err(error),
    }
    reader.read_exact(&mut header[1..]).await?;
    Ok(Some(header))
}

/// Reads exactly `len` bytes. The buffer grows as bytes arrive, so a length that is not true takes no memory.
pub(crate) async fn read_bytes<R: AsyncRead + Unpin>(reader: &mut R, len: u64) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(len.min(1 << 16) as usize);
    let read = (&mut *reader).take(len).read_to_end(&mut bytes).await?;
    if read as u64 != len {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    Ok(bytes)
}

/// Reads `len` bytes and drops them.
pub(crate) async fn skip<R: AsyncRead + Unpin>(reader: &mut R, len: u64) -> io::Result<()> {
    let mut scratch = vec![0; len.min(1 << 16) as usize];
    let mut left = len;
    while left > 0 {
        let piece = left.min(scratch.len() as u64) as usize;
        reader.read_exact(&mut scratch[..piece]).await?;
        left -= piece as u64;
    }
    Ok(())
}

fn cut_short() -> Error {
    Error::internal("a frame is shorter than what it says it holds")
}

/// Builds a head.
#[derive(Default)]
struct Put(Vec<u8>);

impl Put {
    fn u8(&mut self, number: u8) {
        self.0.push(number);
    }
    fn u32(&mut self, number: u32) {
        self.0.extend_from_slice(&number.to_le_bytes());
    }
    fn u64(&mut self, number: u64) {
        self.0.extend_from_slice(&number.to_le_bytes());
    }
    fn len(&mut self, len: usize) {
        self.u64(len as u64);
    }
    fn bytes(&mut self, bytes: &[u8]) {
        self.len(bytes.len());
        self.0.extend_from_slice(bytes);
    }
    fn text(&mut self, text: &str) {
        self.bytes(text.as_bytes());
    }
    fn u32s(&mut self, numbers: &[u32]) {
        self.len(numbers.len());
        numbers.iter().for_each(|number| self.u32(*number));
    }
}

/// Reads a head. Every read fails once the bytes are used up.
struct Get<'a>(&'a [u8]);

impl<'a> Get<'a> {
    fn take(&mut self, len: u64) -> Result<&'a [u8]> {
        let bytes = self.0;
        let len = usize::try_from(len).ok().filter(|len| *len <= bytes.len()).ok_or_else(cut_short)?;
        let (taken, rest) = bytes.split_at(len);
        self.0 = rest;
        Ok(taken)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64_at(self.take(8)?, 0))
    }
    fn len(&mut self) -> Result<usize> {
        usize::try_from(self.u64()?).map_err(|_| cut_short())
    }
    fn bytes(&mut self) -> Result<&'a [u8]> {
        let len = self.u64()?;
        self.take(len)
    }
    fn text(&mut self) -> Result<String> {
        let text = self.bytes()?.to_vec();
        String::from_utf8(text).map_err(|_| Error::internal("a text in a frame is not UTF-8"))
    }
    fn u32s(&mut self) -> Result<Vec<u32>> {
        let bytes = self.u64()?.checked_mul(4).ok_or_else(cut_short)?;
        let (numbers, _) = self.take(bytes)?.as_chunks::<4>();
        Ok(numbers.iter().map(|bytes| u32::from_le_bytes(*bytes)).collect())
    }
    /// Refuses bytes that nothing has read.
    fn end(&self) -> Result<()> {
        match self.0 {
            [] => Ok(()),
            _ => Err(Error::internal("a frame is longer than what it holds")),
        }
    }
}

fn type_code(value_type: ValueType) -> u8 {
    match value_type {
        ValueType::Bool => 0,
        ValueType::Int8 => 1,
        ValueType::Int16 => 2,
        ValueType::Int32 => 3,
        ValueType::Int64 => 4,
        ValueType::UInt8 => 5,
        ValueType::UInt16 => 6,
        ValueType::UInt32 => 7,
        ValueType::UInt64 => 8,
        ValueType::Float32 => 9,
        ValueType::Float64 => 10,
    }
}

fn type_of(code: u8) -> Result<ValueType> {
    match code {
        0 => Ok(ValueType::Bool),
        1 => Ok(ValueType::Int8),
        2 => Ok(ValueType::Int16),
        3 => Ok(ValueType::Int32),
        4 => Ok(ValueType::Int64),
        5 => Ok(ValueType::UInt8),
        6 => Ok(ValueType::UInt16),
        7 => Ok(ValueType::UInt32),
        8 => Ok(ValueType::UInt64),
        9 => Ok(ValueType::Float32),
        10 => Ok(ValueType::Float64),
        _ => Err(Error::internal(format!("no type of cells has the code {code}"))),
    }
}

fn kind_code(kind: ErrorKind) -> u8 {
    match kind {
        ErrorKind::Invalid => 1,
        ErrorKind::Unsupported => 2,
        ErrorKind::Data => 3,
        ErrorKind::Io => 4,
        ErrorKind::Memory => 5,
        ErrorKind::Cancelled => 6,
        ErrorKind::Lost => 7,
        ErrorKind::Internal => 8,
    }
}

/// A code that this build does not know is a fault of the engine.
fn kind_of(code: u8) -> ErrorKind {
    match code {
        1 => ErrorKind::Invalid,
        2 => ErrorKind::Unsupported,
        3 => ErrorKind::Data,
        4 => ErrorKind::Io,
        5 => ErrorKind::Memory,
        6 => ErrorKind::Cancelled,
        7 => ErrorKind::Lost,
        _ => ErrorKind::Internal,
    }
}

/// The error of a [`Kind::Failed`] frame.
pub(crate) fn error(head: &[u8]) -> Result<Error> {
    let (code, message) = head.split_first().ok_or_else(cut_short)?;
    Ok(Error { kind: kind_of(*code), message: String::from_utf8_lossy(message).into_owned() })
}

/// The control of a [`Kind::Control`] frame.
pub(crate) fn control(head: Vec<u8>, body: Vec<u8>) -> Result<Control> {
    let text = String::from_utf8(head).map_err(|_| Error::internal("the text of a control is not UTF-8"))?;
    Ok(Control { text, bytes: body.into() })
}

const STATE: u8 = 1;
const NO_STATE: u8 = 2;
const FILES: u8 = 3;
const TABLE: u8 = 4;
const WRITTEN: u8 = 5;

fn cannot_cross(payload: &Payload) -> Error {
    let what = match payload {
        Payload::Block(_) => "a block",
        Payload::Chunk { .. } => "a chunk",
        Payload::Result(_) => "a result that is not encoded",
        Payload::State(_) | Payload::NoState { .. } | Payload::Encoded(_) => "this payload",
    };
    Error::internal(format!("{what} cannot be sent to another process"))
}

/// Whether a payload has a form on the wire: a state, the word that there is none, or an encoded part (including a
/// receipt for chunks already written directly to a shared blob store).
pub(crate) fn check_crosses(payload: &Payload) -> Result<()> {
    match payload {
        Payload::State(_) | Payload::NoState { .. } | Payload::Encoded(_) => Ok(()),
        other => Err(cannot_cross(other)),
    }
}

/// The body of a frame, kept as what it was made from, so that cells are not copied before they are written.
enum Body {
    None,
    Bytes(Bytes),
    /// The cells of its columns, one column after the other, plus optional Arrow IPC stream of hash keys.
    State(State, Option<Bytes>),
    /// The objects one after the other.
    Files(Vec<Bytes>),
}

impl Body {
    fn bytes(&self) -> u64 {
        match self {
            Body::None => 0,
            Body::Bytes(bytes) => bytes.len() as u64,
            Body::State(state, keys) => {
                state.columns.iter().map(|column| column.bytes()).sum::<u64>()
                    + keys.as_ref().map_or(0, |b| b.len() as u64)
                    + state.slots.as_ref().map_or(0, |s| (s.len() * size_of::<u32>()) as u64)
            }
            Body::Files(files) => files.iter().map(|file| file.len() as u64).sum(),
        }
    }
}

/// A frame to write.
pub(crate) struct Frame {
    /// The header and the head, which are written as one piece.
    start: Vec<u8>,
    body: Body,
}

impl Frame {
    fn new(kind: Kind, seq: u64, head: &[u8], body: Body) -> Frame {
        let header = Header { kind, seq, head: head.len() as u64, body: body.bytes() };
        let mut start = Vec::with_capacity(HEADER + head.len());
        start.extend_from_slice(&header.encode());
        start.extend_from_slice(head);
        Frame { start, body }
    }

    /// A frame of a kind that has neither head nor body.
    pub(crate) fn word(kind: Kind, seq: u64) -> Frame {
        Frame::new(kind, seq, &[], Body::None)
    }

    pub(crate) fn control(control: Control) -> Frame {
        Frame::new(Kind::Control, 0, control.text.as_bytes(), Body::Bytes(control.bytes))
    }

    pub(crate) fn failed(error: &Error) -> Frame {
        let mut head = Put::default();
        head.u8(kind_code(error.kind));
        head.0.extend_from_slice(error.message.as_bytes());
        Frame::new(Kind::Failed, 0, &head.0, Body::None)
    }

    /// The frame of a payload with the number `seq`. A table is copied into an Arrow stream here; cells and objects
    /// are not copied. An error for a payload that [`check_crosses`] refuses.
    pub(crate) fn payload(seq: u64, to: To, output: usize, payload: Payload) -> Result<Frame> {
        let mut head = Put::default();
        match to {
            To::Instance { stage, instance } => {
                head.u8(0);
                head.len(stage);
                head.len(instance);
            }
            To::Any { stage } => {
                head.u8(1);
                head.len(stage);
                head.len(0);
            }
        }
        head.len(output);
        let body = match payload {
            Payload::State(state) => {
                head.u8(STATE);
                head.u32(state.group);
                head.u8(state.block.is_some() as u8);
                head.u32(state.block.unwrap_or(0));
                head.len(state.columns.len());
                for column in &state.columns {
                    head.u8(type_code(column.value_type()));
                    head.len(column.len());
                }
                let keys_bytes = match &state.keys {
                    Some(batch) => {
                        let stream = Bytes::from(table_to_stream(batch)?);
                        head.u8(1);
                        head.len(stream.len());
                        Some(stream)
                    }
                    None => {
                        head.u8(0);
                        None
                    }
                };
                match &state.slots {
                    Some(slots) => {
                        head.u8(1);
                        head.len(slots.len());
                    }
                    None => head.u8(0),
                }
                Body::State(state, keys_bytes)
            }
            Payload::NoState { group } => {
                head.u8(NO_STATE);
                head.u32(group);
                Body::None
            }
            Payload::Encoded(Encoded::Files { name, files, cells }) => {
                head.u8(FILES);
                head.text(&name);
                head.u64(cells);
                head.len(files.len());
                let mut objects = Vec::with_capacity(files.len());
                for (path, object) in files {
                    head.text(&path);
                    head.len(object.len());
                    objects.push(object);
                }
                Body::Files(objects)
            }
            Payload::Encoded(Encoded::Table(table)) => {
                head.u8(TABLE);
                Body::Bytes(table_to_stream(&table)?.into())
            }
            Payload::Encoded(Encoded::Written { name, bytes, cells }) => {
                head.u8(WRITTEN);
                head.text(&name);
                head.u64(bytes);
                head.u64(cells);
                Body::None
            }
            other => return Err(cannot_cross(&other)),
        };
        Ok(Frame::new(Kind::Payload, seq, &head.0, body))
    }

    /// The bytes of the frame in the order in which they are written.
    pub(crate) fn parts(&self) -> Vec<&[u8]> {
        let mut parts: Vec<&[u8]> = vec![&self.start[..]];
        match &self.body {
            Body::None => {}
            Body::Bytes(bytes) => parts.push(&bytes[..]),
            Body::State(state, keys) => {
                parts.extend(state.columns.iter().map(|column| column.as_bytes()));
                if let Some(keys) = keys {
                    parts.push(&keys[..]);
                }
                if let Some(slots) = &state.slots {
                    // SAFETY: u32 has no padding and target platforms are little-endian (matching Values::as_bytes).
                    let bytes = unsafe { std::slice::from_raw_parts(slots.as_ptr().cast(), size_of_val(&slots[..])) };
                    parts.push(bytes);
                }
            }
            Body::Files(files) => parts.extend(files.iter().map(|file| &file[..])),
        }
        parts
    }

    /// Bytes of the whole frame.
    pub(crate) fn bytes(&self) -> u64 {
        self.start.len() as u64 + self.body.bytes()
    }
}

/// A payload whose head is read and whose body is still on the connection.
pub(crate) struct Arriving {
    to: To,
    output: usize,
    what: What,
}

/// What the head of a payload says about its body.
enum What {
    /// The type and the number of cells of every column, plus optional Arrow stream length of hash keys and sparse slot count.
    State {
        group: u32,
        block: Option<BlockId>,
        columns: Vec<(ValueType, usize)>,
        keys_len: Option<u64>,
        slots_len: Option<usize>,
    },
    NoState {
        group: u32,
    },
    /// The path and the size of every object.
    Files {
        name: String,
        cells: u64,
        files: Vec<(String, u64)>,
    },
    Table,
    /// A receipt for chunks already written directly to a shared blob store.
    Written {
        name: String,
        bytes: u64,
        cells: u64,
    },
}

impl Arriving {
    /// Reads the head of a payload whose body has `body` bytes, and refuses a head whose sizes are not those bytes.
    pub(crate) fn decode(head: &[u8], body: u64) -> Result<Arriving> {
        let mut head = Get(head);
        let to = match (head.u8()?, head.len()?, head.len()?) {
            (0, stage, instance) => To::Instance { stage, instance },
            (1, stage, _) => To::Any { stage },
            (code, ..) => return Err(Error::internal(format!("no receiver of a payload has the code {code}"))),
        };
        let output = head.len()?;
        // `None` once a sum no longer fits into a number.
        let mut sizes = Some(0u64);
        let mut add = |size: Option<u64>| sizes = sizes.zip(size).and_then(|(sum, size)| sum.checked_add(size));
        let what = match head.u8()? {
            STATE => {
                let (group, has_block, block) = (head.u32()?, head.u8()?, head.u32()?);
                let mut columns = vec![];
                for _ in 0..head.u64()? {
                    let (value_type, cells) = (type_of(head.u8()?)?, head.len()?);
                    add((cells as u64).checked_mul(value_type.size() as u64));
                    columns.push((value_type, cells));
                }
                let keys_len = match head.u8()? {
                    0 => None,
                    1 => {
                        let len = head.u64()?;
                        add(Some(len));
                        Some(len)
                    }
                    code => return Err(Error::internal(format!("invalid state keys flag {code}"))),
                };
                let slots_len = match head.u8()? {
                    0 => None,
                    1 => {
                        let count = head.len()?;
                        add((count as u64).checked_mul(size_of::<u32>() as u64));
                        Some(count)
                    }
                    code => return Err(Error::internal(format!("invalid state slots flag {code}"))),
                };
                What::State { group, block: (has_block != 0).then_some(block), columns, keys_len, slots_len }
            }
            NO_STATE => What::NoState { group: head.u32()? },
            FILES => {
                let (name, cells) = (head.text()?, head.u64()?);
                let mut files = vec![];
                for _ in 0..head.u64()? {
                    let (path, size) = (head.text()?, head.u64()?);
                    add(Some(size));
                    files.push((path, size));
                }
                What::Files { name, cells, files }
            }
            TABLE => {
                add(Some(body));
                What::Table
            }
            WRITTEN => What::Written { name: head.text()?, bytes: head.u64()?, cells: head.u64()? },
            code => return Err(Error::internal(format!("no payload on the wire has the code {code}"))),
        };
        head.end()?;
        if sizes != Some(body) {
            let named = sizes.map_or("more bytes than can be counted".to_string(), |sizes| format!("{sizes} bytes"));
            return Err(Error::internal(format!("the head of a payload names {named}, and its body has {body}")));
        }
        Ok(Arriving { to, output, what })
    }

    /// Reads the body, of `body` bytes. The cells of a state are read into the arrays that will hold them: this is
    /// their only copy on this side.
    pub(crate) async fn read<R: AsyncRead + Unpin>(self, reader: &mut R, body: u64) -> io::Result<Arrived> {
        let body = match self.what {
            What::State { group, block, columns, keys_len, slots_len } => {
                let mut cells = Vec::with_capacity(columns.len());
                for (value_type, len) in columns {
                    let mut column = Values::zeros(value_type, len);
                    reader.read_exact(column.as_bytes_mut()).await?;
                    cells.push(column);
                }
                let keys_stream = match keys_len {
                    Some(len) => Some(read_bytes(reader, len).await?),
                    None => None,
                };
                let slots = match slots_len {
                    Some(count) => {
                        let mut raw = Values::zeros(ValueType::UInt32, count);
                        reader.read_exact(raw.as_bytes_mut()).await?;
                        let Values::UInt32(vec) = raw else { unreachable!() };
                        Some(vec.into_owned())
                    }
                    None => None,
                };
                Unchecked::State(
                    State { group, block, columns: cells, keys: None, slots, lease: Lease::none() },
                    keys_stream,
                )
            }
            What::NoState { group } => Unchecked::Whole(Payload::NoState { group }),
            What::Files { name, cells, files } => {
                let mut objects = Vec::with_capacity(files.len());
                for (path, size) in files {
                    objects.push((path, Bytes::from(read_bytes(reader, size).await?)));
                }
                Unchecked::Whole(Payload::Encoded(Encoded::Files { name, files: objects, cells }))
            }
            What::Table => Unchecked::Stream(read_bytes(reader, body).await?),
            What::Written { name, bytes, cells } => {
                Unchecked::Whole(Payload::Encoded(Encoded::Written { name, bytes, cells }))
            }
        };
        Ok(Arrived { to: self.to, output: self.output, body })
    }
}

/// A payload whose bytes are all read.
pub(crate) struct Arrived {
    pub(crate) to: To,
    pub(crate) output: usize,
    body: Unchecked,
}

/// What is left to do with the bytes of a payload once they are read.
enum Unchecked {
    /// Nothing.
    Whole(Payload),
    /// Its bools are to be looked at, and its optional key stream decoded.
    State(State, Option<Vec<u8>>),
    /// The Arrow stream of a table, to be read.
    Stream(Vec<u8>),
}

impl Arrived {
    /// The payload, checked: a bool is 0 or 1, as `Values::Bool` promises to whoever folds it, and the Arrow stream
    /// of a table is read.
    pub(crate) fn payload(self) -> Result<Payload> {
        match self.body {
            Unchecked::Whole(payload) => Ok(payload),
            Unchecked::State(mut state, keys_stream) => {
                let is_wrong = |cells: &[u8]| cells.iter().any(|cell| *cell > 1);
                if state.columns.iter().any(|column| matches!(column, Values::Bool(cells) if is_wrong(cells))) {
                    return Err(Error::internal("a state on the wire has a bool that is neither 0 nor 1"));
                }
                if let Some(stream) = keys_stream {
                    state.keys = Some(table_from_stream(&stream)?);
                }
                Ok(Payload::State(state))
            }
            Unchecked::Stream(stream) => Ok(Payload::Encoded(Encoded::Table(table_from_stream(&stream)?))),
        }
    }
}

fn table_to_stream(table: &RecordBatch) -> Result<Vec<u8>> {
    let mut stream = vec![];
    let mut writer = StreamWriter::try_new(&mut stream, &table.schema())?;
    writer.write(table)?;
    writer.finish()?;
    drop(writer);
    Ok(stream)
}

fn table_from_stream(stream: &[u8]) -> Result<RecordBatch> {
    let reader = StreamReader::try_new(stream, None)?;
    let schema = reader.schema();
    let mut batches = reader.collect::<std::result::Result<Vec<RecordBatch>, _>>()?;
    match batches.len() {
        0 => Ok(RecordBatch::new_empty(schema)),
        1 => Ok(batches.swap_remove(0)),
        _ => Ok(concat_batches(&schema, &batches)?),
    }
}

const CONSTANT_TABLE: u8 = 0;
const CONSTANT_RASTER: u8 = 1;

/// The wire form of plan constants, for [`Control::bytes`]. A table and the labels of a raster cross as Arrow
/// streams, the runs of a raster as they are.
pub fn encode_constants(constants: &[Constant]) -> Result<Vec<u8>> {
    let mut all = Put::default();
    all.len(constants.len());
    for constant in constants {
        match constant {
            Constant::Table(table) => {
                all.u8(CONSTANT_TABLE);
                all.bytes(&table_to_stream(table)?);
            }
            Constant::Raster(labels) => {
                all.u8(CONSTANT_RASTER);
                all.len(labels.shape[0]);
                all.len(labels.shape[1]);
                all.u32s(&labels.rows);
                all.u32s(&labels.ends);
                all.u32s(&labels.groups);
                // An Arrow stream holds tables, so the labels cross as a table of one column.
                let field = Field::new("values", labels.values.data_type().clone(), true);
                let table = RecordBatch::try_new(Arc::new(Schema::new(vec![field])), vec![labels.values.clone()])?;
                all.bytes(&table_to_stream(&table)?);
            }
        }
    }
    Ok(all.0)
}

/// The constants that [`encode_constants`] wrote, in their order. An error for bytes that it did not write, and for a
/// raster whose runs do not fit its shape, which would otherwise fail where the raster is used.
pub fn decode_constants(bytes: &[u8]) -> Result<Vec<Constant>> {
    let mut all = Get(bytes);
    let mut constants = vec![];
    for _ in 0..all.u64()? {
        constants.push(match all.u8()? {
            CONSTANT_TABLE => Constant::Table(table_from_stream(all.bytes()?)?),
            CONSTANT_RASTER => {
                let shape = [all.len()?, all.len()?];
                let (rows, ends, groups) = (all.u32s()?, all.u32s()?, all.u32s()?);
                let values = table_from_stream(all.bytes()?)?;
                Constant::Raster(Arc::new(labels(shape, rows, ends, groups, &values)?))
            }
            code => return Err(Error::internal(format!("no constant on the wire has the code {code}"))),
        });
    }
    all.end()?;
    Ok(constants)
}

/// Puts a raster of labels together again, and checks what `Labels::runs` relies on when it takes the runs of a row.
fn labels(shape: [usize; 2], rows: Vec<u32>, ends: Vec<u32>, groups: Vec<u32>, values: &RecordBatch) -> Result<Labels> {
    let wrong = || Error::internal("a raster of labels on the wire does not fit together");
    let [values] = values.columns() else { return Err(wrong()) };
    Labels::from_parts(shape, rows, ends, groups, values.clone()).map_err(|_| wrong())
}

#[cfg(test)]
mod tests {
    use std::future::Future;
    use std::pin::Pin;
    use std::task::{Context, Poll};

    use arrow::array::{ArrayRef, Float64Array, Int32Array, StringArray, UInt16Array};
    use arrow::datatypes::DataType;
    use nautilus_core::Native;
    use tokio::io::ReadBuf;

    use super::*;

    fn block_on<T>(work: impl Future<Output = T>) -> T {
        tokio::runtime::Builder::new_current_thread().build().expect("a runtime").block_on(work)
    }

    /// Writes a payload as a frame and reads the frame back, as the two ends of a connection do.
    fn cross(to: To, output: usize, payload: Payload) -> (To, usize, Payload) {
        let frame = Frame::payload(7, to, output, payload).expect("a frame");
        let bytes = frame.parts().concat();
        assert_eq!(frame.bytes(), bytes.len() as u64);
        block_on(async {
            let mut reader = &bytes[..];
            let header = Header::decode(&read_header(&mut reader).await.unwrap().expect("a header")).unwrap();
            assert_eq!((header.kind, header.seq, header.bytes()), (Kind::Payload, 7, bytes.len() as u64));
            let head = read_bytes(&mut reader, header.head).await.unwrap();
            let arriving = Arriving::decode(&head, header.body).unwrap();
            let arrived = arriving.read(&mut reader, header.body).await.unwrap();
            assert!(reader.is_empty(), "the body is longer than what was read of it");
            (arrived.to, arrived.output, arrived.payload().unwrap())
        })
    }

    fn table() -> RecordBatch {
        let schema = Schema::new(vec![
            Field::new("name", DataType::Utf8, true),
            Field::new("count", DataType::Int32, false),
            Field::new("mean", DataType::Float64, true),
        ]);
        let names: ArrayRef = Arc::new(StringArray::from(vec![Some("a"), None, Some("c")]));
        let counts: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 3]));
        let means: ArrayRef = Arc::new(Float64Array::from(vec![Some(0.5), Some(f64::MAX), None]));
        RecordBatch::try_new(Arc::new(schema), vec![names, counts, means]).unwrap()
    }

    #[test]
    fn a_state_of_every_type_of_cells_crosses_as_it_is() {
        let columns = vec![
            Values::Bool(vec![0, 1, 1].into()),
            i8::values(vec![i8::MIN, -1, i8::MAX]),
            i16::values(vec![i16::MIN, 7]),
            i32::values(vec![i32::MIN, i32::MAX]),
            i64::values(vec![i64::MIN, 0, i64::MAX]),
            u8::values(vec![0, 255]),
            u16::values(vec![u16::MAX]),
            u32::values(Vec::<u32>::new()),
            u64::values(vec![u64::MAX, 1]),
            f32::values(vec![f32::MIN_POSITIVE, -0.0, f32::INFINITY]),
            f64::values(vec![f64::NAN, 1e-300, f64::MAX]),
        ];
        let sent: Vec<_> = columns.iter().map(|column| (column.value_type(), column.as_bytes().to_vec())).collect();
        let state = State { group: 9, block: Some(4), columns, keys: None, slots: None, lease: Lease::none() };
        let to = To::Instance { stage: 2, instance: 5 };
        let (got_to, output, payload) = cross(to, 3, Payload::State(state));
        assert_eq!((got_to, output), (to, 3));
        let Payload::State(state) = payload else { panic!("{payload:?} is no state") };
        assert_eq!((state.group, state.block, state.lease.bytes()), (9, Some(4), 0));
        let got: Vec<_> =
            state.columns.iter().map(|column| (column.value_type(), column.as_bytes().to_vec())).collect();
        assert_eq!(got, sent);
    }

    #[test]
    fn a_state_of_all_blocks_and_one_without_columns_cross() {
        let state = State { group: 0, block: None, columns: vec![], keys: None, slots: None, lease: Lease::none() };
        let (to, _, payload) = cross(To::Any { stage: 3 }, 0, Payload::State(state));
        assert_eq!(to, To::Any { stage: 3 });
        let Payload::State(state) = payload else { panic!("{payload:?} is no state") };
        assert_eq!((state.block, state.columns.len(), state.slots), (None, 0, None));
    }

    #[test]
    fn a_sparse_state_crosses_with_its_slots() {
        let state = State {
            group: 3,
            block: None,
            columns: vec![i64::values(vec![10, 20, 30]), f64::values(vec![1.5, 2.5, 3.5])],
            keys: None,
            slots: Some(vec![7, 42_000, 4_000_000]),
            lease: Lease::none(),
        };
        let (_, _, payload) = cross(To::Instance { stage: 2, instance: 0 }, 0, Payload::State(state));
        let Payload::State(got) = payload else { panic!("{payload:?} is no state") };
        assert_eq!(got.group, 3);
        assert_eq!(got.slots, Some(vec![7, 42_000, 4_000_000]));
        assert_eq!(i64::slice(&got.columns[0]), Some(&[10, 20, 30][..]));
        assert_eq!(f64::slice(&got.columns[1]), Some(&[1.5, 2.5, 3.5][..]));
    }

    #[test]
    fn the_word_that_there_is_no_state_crosses() {
        let (_, output, payload) = cross(To::Instance { stage: 2, instance: 0 }, 1, Payload::NoState { group: 77 });
        assert!(matches!(payload, Payload::NoState { group: 77 }), "{payload:?}");
        assert_eq!(output, 1);
    }

    #[test]
    fn the_objects_of_a_compressed_part_cross() {
        let files = vec![
            ("c/0/0".to_string(), Bytes::from_static(b"first")),
            ("c/0/1".to_string(), Bytes::new()),
            ("c/1/0".to_string(), Bytes::from(vec![9; 100_000])),
        ];
        let part = Encoded::Files { name: "ndvi/c/0".to_string(), files: files.clone(), cells: 12 };
        let (_, _, payload) = cross(To::Any { stage: 3 }, 0, Payload::Encoded(part));
        let Payload::Encoded(Encoded::Files { name, files: got, cells }) = payload else { panic!("{payload:?}") };
        assert_eq!((name.as_str(), cells), ("ndvi/c/0", 12));
        assert_eq!(got, files);
    }

    #[test]
    fn a_table_crosses_with_its_schema_and_its_missing_values() {
        let (_, _, payload) = cross(To::Any { stage: 3 }, 2, Payload::Encoded(Encoded::Table(table())));
        let Payload::Encoded(Encoded::Table(got)) = payload else { panic!("{payload:?}") };
        assert_eq!(got, table());
        let empty = RecordBatch::new_empty(table().schema());
        let (_, _, payload) = cross(To::Any { stage: 3 }, 2, Payload::Encoded(Encoded::Table(empty.clone())));
        let Payload::Encoded(Encoded::Table(got)) = payload else { panic!("{payload:?}") };
        assert_eq!(got, empty);
    }

    #[test]
    fn a_written_receipt_crosses_without_body_bytes() {
        let make = || Payload::Encoded(Encoded::Written { name: "0/1".to_string(), bytes: 4096, cells: 64 });
        assert!(check_crosses(&make()).is_ok());
        let frame = Frame::payload(0, To::Any { stage: 3 }, 0, make()).unwrap();
        assert_eq!(frame.body.bytes(), 0);
        let (_, output, got) = cross(To::Any { stage: 3 }, 2, make());
        assert_eq!(output, 2);
        let Payload::Encoded(Encoded::Written { name, bytes, cells }) = got else { panic!("{got:?}") };
        assert_eq!((name.as_str(), bytes, cells), ("0/1", 4096, 64));
        // Unencoded payloads still cannot cross.
        let unencoded = Payload::Block(nautilus_core::FetchedBlock {
            split: Arc::new(nautilus_core::Split { item: 0, blocks: vec![0], reads: vec![], decoded_bytes: 0 }),
            index: 0,
            bytes: vec![],
        });
        assert!(check_crosses(&unencoded).is_err());
        let error = Frame::payload(0, To::Any { stage: 3 }, 0, unencoded).err().expect("a refusal");
        assert_eq!(error.kind, ErrorKind::Internal);
        assert!(error.message.contains("a block"), "{error}");
        assert!(check_crosses(&Payload::NoState { group: 0 }).is_ok());
    }

    #[test]
    fn a_bool_that_is_neither_0_nor_1_is_refused() {
        let state = State {
            group: 0,
            block: None,
            columns: vec![u8::values(vec![0, 2])],
            keys: None,
            slots: None,
            lease: Lease::none(),
        };
        let frame = Frame::payload(0, To::Any { stage: 2 }, 0, Payload::State(state)).unwrap();
        let mut bytes = frame.parts().concat();
        // The code of the column's type follows the receiver, the output, the kind, the group, the block and the
        // number of columns.
        let code = HEADER + 17 + 8 + 1 + 4 + 5 + 8;
        assert_eq!(bytes[code], type_code(ValueType::UInt8));
        bytes[code] = type_code(ValueType::Bool);
        let refused = block_on(async {
            let mut reader = &bytes[HEADER..];
            let header = Header::decode(bytes[..HEADER].try_into().unwrap()).unwrap();
            let head = read_bytes(&mut reader, header.head).await.unwrap();
            let arriving = Arriving::decode(&head, header.body).unwrap();
            arriving.read(&mut reader, header.body).await.unwrap().payload()
        });
        assert!(refused.unwrap_err().message.contains("neither 0 nor 1"));
    }

    #[test]
    fn a_head_that_does_not_fit_its_body_is_an_error_and_no_panic() {
        let state = State {
            group: 1,
            block: None,
            columns: vec![u16::values(vec![1, 2, 3])],
            keys: None,
            slots: None,
            lease: Lease::none(),
        };
        let frame = Frame::payload(0, To::Any { stage: 2 }, 0, Payload::State(state)).unwrap();
        let bytes = frame.parts().concat();
        let header = Header::decode(bytes[..HEADER].try_into().unwrap()).unwrap();
        let head = &bytes[HEADER..HEADER + header.head as usize];
        assert!(Arriving::decode(head, header.body).is_ok());
        assert!(Arriving::decode(head, header.body + 1).is_err());
        for cut in 0..head.len() {
            assert!(Arriving::decode(&head[..cut], header.body).is_err(), "a head cut at {cut} was accepted");
        }
        let mut longer = head.to_vec();
        longer.push(0);
        assert!(Arriving::decode(&longer, header.body).is_err());
        // A number of columns that is not true runs out of bytes.
        let mut many = head.to_vec();
        let count = 17 + 8 + 1 + 4 + 5;
        many[count..count + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(Arriving::decode(&many, header.body).is_err());
    }

    #[test]
    fn a_header_says_what_follows_and_refuses_what_no_frame_begins_with() {
        let header = Header { kind: Kind::Payload, seq: u64::MAX - 1, head: 12, body: 1 << 40 };
        assert_eq!(Header::decode(&header.encode()).unwrap(), header);
        for kind in [Kind::Taken, Kind::Closed, Kind::Done, Kind::End, Kind::Idle] {
            let word = Frame::word(kind, 5).parts().concat();
            let read = Header::decode(word[..].try_into().unwrap()).unwrap();
            assert_eq!(read, Header { kind, seq: 5, head: 0, body: 0 });
        }
        let mut unknown = header.encode();
        unknown[0] = 200;
        assert_eq!(Header::decode(&unknown).unwrap_err().kind, ErrorKind::Internal);
        let with_body = Header { kind: Kind::Done, seq: 0, head: 0, body: 1 };
        assert!(Header::decode(&with_body.encode()).is_err());
        let long = Header { kind: Kind::Control, seq: 0, head: LONGEST_HEAD + 1, body: 0 };
        assert!(Header::decode(&long.encode()).is_err());
        // What a listener with a secret says first is told apart from other bytes that are no frame.
        let mut hello = [7; HEADER];
        hello[..4].copy_from_slice(auth::MAGIC);
        let error = Header::decode(&hello).unwrap_err();
        assert_eq!(error.kind, ErrorKind::Invalid);
        assert!(error.message.contains("cluster secret"), "{error}");
    }

    #[test]
    fn a_connection_that_closes_between_two_frames_is_told_from_one_that_breaks_within() {
        block_on(async {
            let mut nothing: &[u8] = &[];
            assert!(read_header(&mut nothing).await.unwrap().is_none());
            let mut half: &[u8] = &[1; HEADER - 1];
            let error = read_header(&mut half).await.unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
            let mut short: &[u8] = &[0; 10];
            assert_eq!(read_bytes(&mut short, 11).await.unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
            let mut long: &[u8] = &[0; 100_000];
            skip(&mut long, 99_999).await.unwrap();
            assert_eq!(long.len(), 1);
        });
    }

    /// A connection that ends as one under TLS does when the other side has not said that it closes.
    struct Unsaid;

    impl AsyncRead for Unsaid {
        fn poll_read(self: Pin<&mut Self>, _: &mut Context<'_>, _: &mut ReadBuf<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Err(io::ErrorKind::UnexpectedEof.into()))
        }
    }

    #[test]
    fn an_end_between_two_frames_without_the_closing_message_of_tls_is_not_taken_for_a_cut_frame() {
        let error = block_on(read_header(&mut Unsaid)).unwrap_err();
        assert_ne!(error.kind(), io::ErrorKind::UnexpectedEof);
        assert_eq!(error.to_string(), "it was closed without the closing message of TLS");
        // Within a frame it is a cut frame, with or without TLS.
        let error = block_on(read_bytes(&mut Unsaid, 3)).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn a_control_and_an_error_cross() {
        let sent = Control { text: "{\"go\": true}".to_string(), bytes: vec![0, 255, 7].into() };
        let bytes = Frame::control(sent.clone()).parts().concat();
        let header = Header::decode(bytes[..HEADER].try_into().unwrap()).unwrap();
        assert_eq!((header.kind, header.head, header.body), (Kind::Control, 12, 3));
        let (head, body) = bytes[HEADER..].split_at(header.head as usize);
        assert_eq!(control(head.to_vec(), body.to_vec()).unwrap(), sent);
        assert!(control(vec![0xff], vec![]).is_err());

        use ErrorKind::*;
        for kind in [Invalid, Unsupported, Data, Io, Memory, Cancelled, Lost, Internal] {
            let sent = Error { kind, message: "tile 7 of s3://bucket/a.tif is cut short".to_string() };
            let bytes = Frame::failed(&sent).parts().concat();
            let header = Header::decode(bytes[..HEADER].try_into().unwrap()).unwrap();
            assert_eq!((header.kind, header.body), (Kind::Failed, 0));
            let got = error(&bytes[HEADER..]).unwrap();
            assert_eq!((got.kind, got.message), (sent.kind, sent.message));
        }
        assert_eq!(error(&[250, b'x']).unwrap().kind, Internal);
        assert!(error(&[]).is_err());
    }

    #[test]
    fn constants_cross() {
        let cells: Vec<u16> = vec![5, 5, 9, 9, 0, 5, 7, 7, 7, 0, 0, 0];
        let raster = Labels::new(&cells, [3, 4], Some(0)).unwrap();
        let sent = vec![Constant::Table(table()), Constant::Raster(Arc::new(raster)), Constant::Table(table())];
        let got = decode_constants(&encode_constants(&sent).unwrap()).unwrap();
        assert_eq!(got.len(), 3);
        for at in [0, 2] {
            let Constant::Table(got) = &got[at] else { panic!("{:?} is no table", got[at]) };
            assert_eq!(*got, table());
        }
        let (Constant::Raster(sent), Constant::Raster(got)) = (&sent[1], &got[1]) else { panic!("no raster") };
        assert_eq!((got.shape, &got.rows, &got.ends, &got.groups), (sent.shape, &sent.rows, &sent.ends, &sent.groups));
        let labels = got.values.as_any().downcast_ref::<UInt16Array>().expect("labels of the type that was sent");
        assert_eq!(labels.values().to_vec(), vec![5, 7, 9]);
        assert_eq!(got.runs(1, 0..4).collect::<Vec<_>>(), sent.runs(1, 0..4).collect::<Vec<_>>());

        assert!(decode_constants(&encode_constants(&[]).unwrap()).unwrap().is_empty());
    }

    #[test]
    fn constants_that_are_cut_or_do_not_fit_together_are_refused() {
        let raster = Labels::new(&[1u8, 1, 2, 2], [2, 2], None).unwrap();
        let bytes = encode_constants(&[Constant::Raster(Arc::new(raster))]).unwrap();
        for cut in 0..bytes.len() {
            assert!(decode_constants(&bytes[..cut]).is_err(), "constants cut at {cut} were accepted");
        }
        // The first number after the count, the code and the shape is the length of `rows`, then come its entries:
        // the second row is made to begin after the last run.
        let mut wrong = bytes.clone();
        let second_row = 8 + 1 + 16 + 8 + 4;
        wrong[second_row..second_row + 4].copy_from_slice(&9u32.to_le_bytes());
        assert!(decode_constants(&wrong).unwrap_err().message.contains("does not fit together"));
    }
}
