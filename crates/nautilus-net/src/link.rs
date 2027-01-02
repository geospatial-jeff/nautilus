//! One connection: the task that reads it, the task that writes it, and what the engine does with it before a run.
//!
//! A connection is used in two ways, one after the other. Before a run the engine talks on it ([`Connection`]), and
//! a control that arrives waits until the engine asks for it. For the run, `Links` takes the connection over
//! ([`Link::adopt`]): from then on the same two tasks pass on what arrives as they read it.
//!
//! What must not be broken here:
//!
//! - **One task writes and one task reads, each a frame at a time.** Nothing else keeps the frames of a connection
//!   in order.
//! - **The task that reads stops at the first frame of a run until a run has the connection.** The other side may
//!   begin its run while this side still talks, and such a frame has nowhere to go before.
//! - **A link ends once** ([`Link::end`]), whatever ends it: the other side, the system, a call of this side, a task
//!   that is dropped. The first cause is the one that is told. Afterwards both tasks are gone, the socket is closed,
//!   and every call that waited on the link has returned.
//! - **The task that reads says why a connection has ended, if it can.** A write often fails because the other side
//!   has closed, and what it said before, such as its error, is then still to be read. So a write that fails stops
//!   the writing at once and ends the link only [`LAST_WORDS`] later, if the task that reads has not ended it first.
//! - **Each side closes its own direction in order.** The side whose line is shut first ([`Link::shut`]) writes
//!   what is in line, says that nothing follows, and goes on reading until the other side has closed too. The
//!   system answers bytes that arrive on a closed socket with a reset, and the other side may then lose what it
//!   has not read yet: the last that this side wrote, which is often the error of the run. The other side, when
//!   its task that reads comes to that end, drops what it has in line, says in its own direction that nothing
//!   follows, and ends the link. With TLS it is the closing message of TLS that says so, and a side that ended
//!   without it would be read as a connection that was cut.
//! - **Only a wait for bytes counts as silence** ([`SILENCE`], [`Timed`]). A task that waits for room or for a run
//!   does not read, on purpose, and no limit may lie around those waits; the crate's documentation says why.
//! - **A frame of the kind `Idle` waits for no run and changes nothing.** It also comes before a run has the
//!   connection, so the task that reads drops it where it reads it.
//! - **No lock of a link is held while the engine or the run is called,** with one exception that [`Link::adopt`]
//!   explains. The calls come back into this crate.

use std::collections::VecDeque;
use std::convert::Infallible;
use std::io;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError, Weak};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use crossbeam_channel::{RecvTimeoutError, bounded};
use nautilus_core::telemetry::{PeerRecorder, TransportRecorder};
use nautilus_core::{Error, Payload, Result, To};
use tokio::io::{AsyncRead, AsyncWrite, AsyncWriteExt, BufReader, BufWriter, ReadBuf, ReadHalf, WriteHalf};
use tokio::sync::Notify;
use tokio::task::AbortHandle;
use tokio::time::{Sleep, sleep_until, timeout};

use crate::links::{Arrival, Run};
use crate::wire::{self, Arriving, Control, Frame, Header, Kind};
use crate::{lock, not_on_net_thread, remaining, until};

/// Bytes that the task that reads asks the system for at a time. A body that is larger is read straight into its
/// place.
const READ_AHEAD: usize = 1 << 16;
/// Bytes of a frame that the task that writes gathers before it hands them to the system: a frame that is smaller
/// leaves in one write, and so do the small parts of a larger one that follow each other. A part of this size or
/// more is written as it lies and not copied.
const GATHER: usize = 1 << 16;
/// The most that is written in one piece. After each piece [`Link::written`] moves, by which [`Connection::send`]
/// tells a slow connection from one that stands still.
const PIECE: usize = 1 << 20;
/// How long [`Connection::send`] waits without a byte being written before it gives the connection up. It looks
/// once in this time whether [`Link::written`] has moved, so it gives up one to two of these times after the count
/// last moved. A piece under [`GATHER`] bytes moves the count when it is gathered, so a look can find the count
/// moved by bytes that the system has not taken.
const STALL: Duration = Duration::from_secs(30);
/// How long the task that reads has, after a write has failed, to come to what the other side said last.
const LAST_WORDS: Duration = Duration::from_secs(2);
/// How long the task that reads gives the task that writes to close this side's direction, once the other side has
/// closed. A side that closed in order still reads, so only a frame that is being written takes longer, and that
/// frame is then cut.
const CLOSE: Duration = Duration::from_secs(1);
/// How long the task that writes has nothing to write before it writes a frame of the kind [`Kind::Idle`], so that
/// the other side reads something from a live process about this often.
pub(crate) const IDLE_TIME: Duration = Duration::from_secs(5);
/// How long the task that reads waits for a byte before it ends the link as broken.
///
/// It is six times [`IDLE_TIME`] because a live process can be late. Its task that writes shares the two threads of
/// the net with all connections of its process, and gets no turn while both make a step that does not wait: one
/// encodes or decodes the Arrow stream of a table, encrypts or decrypts for TLS, or calls into the run. A silence
/// that such a step could reach would end the links of a process that is only busy, so this stays well above the
/// idle time and the longest such step together.
pub(crate) const SILENCE: Duration = Duration::from_secs(30);

/// [`IDLE_TIME`] and [`SILENCE`], or the shorter times that a test gave its `Net`.
#[derive(Clone, Copy)]
pub(crate) struct Times {
    pub(crate) idle: Duration,
    pub(crate) silence: Duration,
}

/// A stream that is through TLS, if there is any, and through the handshake.
pub(crate) trait Io: AsyncRead + AsyncWrite + Unpin + Send {}
impl<T: AsyncRead + AsyncWrite + Unpin + Send> Io for T {}
pub(crate) type Stream = Box<dyn Io>;
pub(crate) type Reader = BufReader<Timed<ReadHalf<Stream>>>;
pub(crate) type Writer = BufWriter<WriteHalf<Stream>>;

/// The two directions of a stream, each for its task. A read fails when it has waited `silence` for a byte.
pub(crate) fn split(stream: Stream, silence: Duration) -> (Reader, Writer) {
    let (reader, writer) = tokio::io::split(stream);
    let reader = Timed { inner: reader, silence, limit: None, is_waiting: false };
    (BufReader::with_capacity(READ_AHEAD, reader), BufWriter::with_capacity(GATHER, writer))
}

/// The reading direction of a stream, on which a wait for bytes has an end: a read that has waited `silence` and got
/// no byte fails with `no byte arrived for {silence}`.
///
/// The time counts from where a read began to wait, and every read that returns ends that wait. So it limits how
/// long nothing arrives and not how long a body takes that keeps arriving, and no time counts while the task that
/// reads waits for something else than bytes.
pub(crate) struct Timed<R> {
    inner: R,
    silence: Duration,
    /// Runs out when the wait that is under way has lasted `silence`. Made at the first wait.
    limit: Option<Pin<Box<Sleep>>>,
    /// A read waits for bytes, and `limit` is set for that wait.
    is_waiting: bool,
}

impl<R: AsyncRead + Unpin> AsyncRead for Timed<R> {
    fn poll_read(self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &mut ReadBuf<'_>) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        let read = Pin::new(&mut this.inner).poll_read(cx, buf);
        if read.is_ready() {
            this.is_waiting = false;
            return read;
        }
        if !this.is_waiting {
            this.is_waiting = true;
            let end = tokio::time::Instant::now() + this.silence;
            match this.limit.as_mut() {
                Some(limit) => limit.as_mut().reset(end),
                None => this.limit = Some(Box::pin(sleep_until(end))),
            }
        }
        match this.limit.as_mut().map(|limit| limit.as_mut().poll(cx)) {
            Some(Poll::Ready(())) => {
                this.is_waiting = false;
                let silent = format!("no byte arrived for {:?}", this.silence);
                Poll::Ready(Err(io::Error::new(io::ErrorKind::TimedOut, silent)))
            }
            _ => Poll::Pending,
        }
    }
}

/// What waits to be written.
pub(crate) enum Out {
    Control {
        control: Control,
        /// Called when the control is written, for [`Connection::send`], [`Connection::post_held`] and
        /// `Links::control_written`. Dropped without a call if it never is, and never behind a lock of the link.
        written: Option<Box<dyn FnOnce() + Send>>,
    },
    Payload {
        seq: u64,
        to: To,
        output: usize,
        payload: Payload,
    },
    /// The payload with this number has been taken in.
    Taken(u64),
    Closed,
    Done,
    Failed(Error),
    End,
}

/// Why a connection has ended.
#[derive(Clone, Debug)]
pub(crate) enum Ended {
    /// The other side closed it between two frames.
    Closed,
    /// It broke: the system reported an error, it was closed in the middle of a frame or without the closing message
    /// of TLS, no byte arrived for [`SILENCE`], or none could be written for [`STALL`].
    Broken(String),
    /// What arrived is no frame, or what was to be sent has none.
    Fault(Error),
    /// This side closed it.
    Here,
}

impl From<io::Error> for Ended {
    fn from(error: io::Error) -> Self {
        match error.kind() {
            io::ErrorKind::UnexpectedEof => Ended::Broken("it was closed in the middle of a frame".to_string()),
            _ => Ended::Broken(error.to_string()),
        }
    }
}

impl From<Error> for Ended {
    fn from(error: Error) -> Self {
        Ended::Fault(error)
    }
}

/// Where the traffic of a connection is counted during a run.
pub(crate) struct Meter {
    pub(crate) recorder: Arc<TransportRecorder>,
    /// The process at the other end.
    pub(crate) process: usize,
}

struct Outbox {
    line: VecDeque<Out>,
    /// Nothing more is put in line.
    shut: bool,
}

struct ControlTap {
    prefix: &'static str,
    on_control: Arc<dyn Fn(Control) + Send + Sync>,
    on_end: Arc<dyn Fn() + Send + Sync>,
}

struct Inward {
    mode: Mode,
    ended: Option<Ended>,
    tap: Option<ControlTap>,
}

/// Where what arrives goes.
enum Mode {
    /// To the engine, which asks for it.
    Before {
        /// Controls that have arrived and that [`Connection::receive`] has not returned.
        controls: VecDeque<Control>,
        /// The task that reads has come to a frame of the run, so no control follows before a run begins here.
        at_run: bool,
    },
    Run(Run),
}

struct Tasks {
    handles: Vec<AbortHandle>,
    /// The link has ended, so tasks that become known now are aborted at once.
    ended: bool,
}

/// One connection and its two tasks.
pub(crate) struct Link {
    peer: String,
    out: Mutex<Outbox>,
    /// Wakes the task that writes: something is in line, or the line is shut.
    more: Notify,
    /// How long the task that writes has nothing to write before it writes a frame of the kind `Idle`.
    idle: Duration,
    /// Told by the task that writes when it writes no more: it has closed its direction, or a write has failed.
    write_over: Notify,
    inward: Mutex<Inward>,
    /// Told when `inward` changes, for [`Connection::receive`] and [`Link::wait_ended`].
    changed: Condvar,
    /// Wakes the task that reads when a run takes the connection.
    taken_over: Notify,
    tasks: Mutex<Tasks>,
    /// Bytes that the task that writes has handed on so far: to the system, or to what it gathers.
    written: AtomicU64,
    /// A run has the connection, so dropping the [`Connection`] no longer closes it.
    adopted: AtomicBool,
    meter: OnceLock<Meter>,
}

/// Ends the link when a task is dropped before it has ended the link itself: when it is aborted, when the threads of
/// the net end, and when it panics. A task is given one when it is made, so that this also holds for a task that
/// never got to run. A task that leaves the link to the other task takes the link out.
struct Ending(Option<Arc<Link>>);

impl Drop for Ending {
    fn drop(&mut self) {
        let Some(link) = self.0.take() else { return };
        let cause = match std::thread::panicking() {
            true => Ended::Fault(Error::internal("a task of the connection panicked")),
            false => Ended::Here,
        };
        link.end(cause);
    }
}

async fn read(link: Arc<Link>, _ending: Ending, mut reader: Reader, first: Option<Header>) {
    let cause = match link.frames(&mut reader, first).await {
        Ok(never) => match never {},
        Err(cause) => cause,
    };
    if matches!(cause, Ended::Closed) {
        // This side closes its direction before the link ends: the task that writes finds its line shut and empty,
        // and shuts the stream. If that task has stopped before, it has told so, and this does not wait.
        link.stop_writing();
        link.more.notify_one();
        let _ = timeout(CLOSE, link.write_over.notified()).await;
    }
    link.end(cause);
}

async fn write(link: Arc<Link>, mut ending: Ending, mut writer: Writer) {
    loop {
        let next = {
            let mut outbox = lock(&link.out);
            match outbox.line.pop_front() {
                Some(out) => Some(out),
                None if outbox.shut => break,
                None => None,
            }
        };
        let written = match next {
            Some(out) => link.write_out(&mut writer, out).await,
            // `push` leaves a permit if nobody waits here yet, so what it put in line meanwhile is not missed.
            None => match timeout(link.idle, link.more.notified()).await {
                Ok(()) => continue,
                // Nothing to write for that long: the other side is to read that this one is still there. The
                // frame is none of a run, and is not counted in the traffic of one.
                Err(_) => link.write_frame(&mut writer, Frame::word(Kind::Idle, 0)).await,
            },
        };
        if let Err(cause) = written {
            link.stop_writing();
            link.write_over.notify_one();
            if matches!(cause, Ended::Broken(_)) {
                tokio::time::sleep(LAST_WORDS).await;
            }
            link.end(cause);
            return;
        }
    }
    // The line is shut and written. The other side is told that nothing follows, and the link is left to the task
    // that reads: it ends the link when the other side has closed too, and waits for this if the other side closed
    // first.
    let _ = writer.shutdown().await;
    link.write_over.notify_one();
    ending.0 = None;
}

impl Link {
    /// Starts the two tasks of a connection. `first` is the header of the first frame if it is read already, and
    /// `idle` is [`IDLE_TIME`] unless a test has another. To be called in a task of the net, which is where
    /// connections are made.
    pub(crate) fn start(
        reader: Reader,
        writer: Writer,
        peer: String,
        first: Option<Header>,
        idle: Duration,
    ) -> Arc<Link> {
        let link = Arc::new(Link {
            peer,
            out: Mutex::new(Outbox { line: VecDeque::new(), shut: false }),
            more: Notify::new(),
            idle,
            write_over: Notify::new(),
            inward: Mutex::new(Inward {
                mode: Mode::Before { controls: VecDeque::new(), at_run: false },
                ended: None,
                tap: None,
            }),
            changed: Condvar::new(),
            taken_over: Notify::new(),
            tasks: Mutex::new(Tasks { handles: vec![], ended: false }),
            written: AtomicU64::new(0),
            adopted: AtomicBool::new(false),
            meter: OnceLock::new(),
        });
        let ending = || Ending(Some(link.clone()));
        let reading = tokio::spawn(read(link.clone(), ending(), reader, first));
        let writing = tokio::spawn(write(link.clone(), ending(), writer));
        let handles = vec![reading.abort_handle(), writing.abort_handle()];
        let mut tasks = lock(&link.tasks);
        match tasks.ended {
            // A task has ended the link already, and found no handle of the other to abort it.
            true => handles.iter().for_each(AbortHandle::abort),
            false => tasks.handles = handles,
        }
        drop(tasks);
        link
    }

    /// The other end, as it was dialed or accepted.
    pub(crate) fn peer(&self) -> &str {
        &self.peer
    }

    fn meter(&self) -> Option<&PeerRecorder> {
        let meter = self.meter.get()?;
        meter.recorder.peers.get(meter.process)
    }

    fn received(&self, header: &Header) {
        if let Some(meter) = self.meter() {
            meter.frames_received.add(1);
            meter.bytes_received.add(header.bytes());
        }
    }

    /// Puts something in line to be written. `false` if the line is shut, and `out` is then dropped.
    pub(crate) fn push(&self, out: Out) -> bool {
        let mut outbox = lock(&self.out);
        if outbox.shut {
            return false;
        }
        outbox.line.push_back(out);
        drop(outbox);
        self.more.notify_one();
        true
    }

    /// Takes out of line the payloads that are not being written yet, when nobody is to get them any more.
    pub(crate) fn drop_payloads(&self) {
        let mut outbox = lock(&self.out);
        let line = std::mem::take(&mut outbox.line);
        let (dropped, kept): (VecDeque<Out>, VecDeque<Out>) =
            line.into_iter().partition(|out| matches!(out, Out::Payload { .. }));
        outbox.line = kept;
        drop(outbox);
        // Not behind the lock, for which the threads of the run wait when they send: giving back the memory of many
        // payloads takes time.
        drop(dropped);
    }

    /// Shuts the line: nothing more is put in it, and the task that writes writes what is in it and closes its
    /// direction. The link ends when the other side has closed too ([`Link::wait_ended`]), or when [`Link::end`] is
    /// called.
    pub(crate) fn shut(&self) {
        lock(&self.out).shut = true;
        self.more.notify_one();
    }

    /// Whether the link has ended.
    pub(crate) fn has_ended(&self) -> bool {
        lock(&self.inward).ended.is_some()
    }

    /// Waits until the link has ended, or until `deadline`.
    pub(crate) fn wait_ended(&self, deadline: Option<Instant>) {
        let mut inward = lock(&self.inward);
        while inward.ended.is_none() {
            let patience = remaining(deadline);
            if patience.is_zero() {
                return;
            }
            inward = self.changed.wait_timeout(inward, patience).unwrap_or_else(PoisonError::into_inner).0;
        }
    }

    fn stop_writing(&self) {
        let mut outbox = lock(&self.out);
        outbox.shut = true;
        let line = std::mem::take(&mut outbox.line);
        drop(outbox);
        // Not behind the lock, as in `drop_payloads`. Whoever waits for a control of the line learns here that it
        // will not be written.
        drop(line);
    }

    /// Hands the connection to a run: what arrives from now on goes to `run`, and the traffic is counted in `meter`.
    /// Controls that have arrived and that the engine has not asked for go to `on_control`, in their order. Returns
    /// why the connection has ended, if it has; an end after this call is told to `run`.
    ///
    /// `on_control` is called behind the lock of the link, against the rule of this file: the task that reads
    /// passes on its next control only when it has the lock, so these come first. `on_control` must not wait.
    pub(crate) fn adopt(&self, run: Run, meter: Option<Meter>, on_control: impl FnMut(Control)) -> Option<Ended> {
        if let Some(meter) = meter {
            let _ = self.meter.set(meter);
        }
        let mut inward = lock(&self.inward);
        if let Mode::Before { controls, .. } = std::mem::replace(&mut inward.mode, Mode::Run(run)) {
            controls.into_iter().for_each(on_control);
        }
        let ended = inward.ended.clone();
        drop(inward);
        self.taken_over.notify_waiters();
        ended
    }

    /// Ends the link, unless it has ended: nothing more is written or read, what is in line is dropped, the socket
    /// is closed, and a run that has the connection is told `cause`. Does not wait, so any thread may call it.
    pub(crate) fn end(&self, cause: Ended) {
        let (run, on_end) = {
            let mut inward = lock(&self.inward);
            if inward.ended.is_some() {
                return;
            }
            inward.ended = Some(cause.clone());
            let on_end = inward.tap.take().map(|tap| tap.on_end);
            let run = match &inward.mode {
                Mode::Run(run) => Some(run.clone()),
                Mode::Before { .. } => None,
            };
            (run, on_end)
        };
        self.stop_writing();
        let handles = {
            let mut tasks = lock(&self.tasks);
            tasks.ended = true;
            std::mem::take(&mut tasks.handles)
        };
        // The tasks own the two halves of the stream, which is closed when both are dropped.
        handles.iter().for_each(AbortHandle::abort);
        self.changed.notify_all();
        if let Some(on_end) = on_end {
            on_end();
        }
        if let Some(run) = run {
            run.gone(cause);
        }
    }

    /// The error of a call that cannot be served because the connection has ended, or can no longer be written.
    pub(crate) fn lost(&self) -> Error {
        match &lock(&self.inward).ended {
            Some(Ended::Broken(cause)) => Error::lost(format!("the connection to {} broke: {cause}", self.peer)),
            Some(Ended::Fault(error)) => error.clone().at(&self.peer),
            Some(Ended::Here) => Error::lost(format!("the connection to {} is closed", self.peer)),
            Some(Ended::Closed) | None => Error::lost(format!("{} closed the connection", self.peer)),
        }
    }

    /// Writes one entry of the line as a frame. An error ends the writing: the connection is then in the middle of a
    /// frame.
    async fn write_out(&self, writer: &mut Writer, out: Out) -> std::result::Result<(), Ended> {
        let (frame, written) = match out {
            Out::Control { control, written } => (Frame::control(control), written),
            Out::Payload { seq, to, output, payload } => {
                let start = Instant::now();
                let frame = Frame::payload(seq, to, output, payload);
                if let Some(meter) = self.meter() {
                    meter.encode_nanos.add(start.elapsed().as_nanos() as u64);
                }
                (frame?, None)
            }
            Out::Taken(seq) => (Frame::word(Kind::Taken, seq), None),
            Out::Closed => (Frame::word(Kind::Closed, 0), None),
            Out::Done => (Frame::word(Kind::Done, 0), None),
            Out::End => (Frame::word(Kind::End, 0), None),
            Out::Failed(error) => (Frame::failed(&error), None),
        };
        let bytes = frame.bytes();
        self.write_frame(writer, frame).await?;
        if let Some(meter) = self.meter() {
            meter.frames_sent.add(1);
            meter.bytes_sent.add(bytes);
        }
        if let Some(written) = written {
            written();
        }
        Ok(())
    }

    /// Writes one frame whole. An error leaves the connection in the middle of a frame.
    async fn write_frame(&self, writer: &mut Writer, frame: Frame) -> std::result::Result<(), Ended> {
        for part in frame.parts() {
            for piece in part.chunks(PIECE) {
                writer.write_all(piece).await?;
                self.written.fetch_add(piece.len() as u64, SeqCst);
            }
        }
        // The frame is complete. Its parts under `GATHER` bytes have only been gathered until here, and TLS may
        // still hold what the socket did not take at once.
        writer.flush().await?;
        Ok(())
    }

    /// Reads frames and passes them on, until the connection ends. `first` is a header that is read already.
    async fn frames(&self, reader: &mut Reader, mut first: Option<Header>) -> std::result::Result<Infallible, Ended> {
        let mut run = None;
        loop {
            // The end of the link aborts this task, but only where it next waits, and frames that have arrived
            // already are read without waiting.
            if lock(&self.inward).ended.is_some() {
                return Err(Ended::Here);
            }
            let header = match first.take() {
                Some(header) => header,
                None => match wire::read_header(reader).await? {
                    Some(header) => Header::decode(&header)?,
                    None => return Err(Ended::Closed),
                },
            };
            match header.kind {
                Kind::Control => {
                    let head = wire::read_bytes(reader, header.head).await?;
                    let body = wire::read_bytes(reader, header.body).await?;
                    self.received(&header);
                    self.control(&mut run, wire::control(head, body)?)?;
                }
                Kind::Payload => {
                    let run = self.run(&mut run).await;
                    let head = wire::read_bytes(reader, header.head).await?;
                    let start = Instant::now();
                    let arriving = Arriving::decode(&head, header.body)?;
                    let mut decoding = start.elapsed();
                    // Until there is room the body stays on the connection, and with it everything behind it.
                    let Some(space) = run.room().take(header.body).await else {
                        // The run is over here. What it is still sent is read only to get to the controls behind.
                        wire::skip(reader, header.body).await?;
                        self.received(&header);
                        continue;
                    };
                    let arrived = arriving.read(reader, header.body).await?;
                    self.received(&header);
                    let (to, output) = (arrived.to, arrived.output);
                    let start = Instant::now();
                    let payload = arrived.payload()?;
                    decoding += start.elapsed();
                    if let Some(meter) = self.meter() {
                        meter.decode_nanos.add(decoding.as_nanos() as u64);
                    }
                    run.arrived(Arrival::Payload { to, output, payload, space, seq: header.seq })?;
                }
                Kind::Taken | Kind::Closed | Kind::Done | Kind::End | Kind::Failed => {
                    let run = self.run(&mut run).await;
                    let head = wire::read_bytes(reader, header.head).await?;
                    self.received(&header);
                    match header.kind {
                        Kind::Taken => run.taken(header.seq)?,
                        Kind::Closed => run.arrived(Arrival::Closed)?,
                        Kind::Done => run.arrived(Arrival::Done)?,
                        Kind::End => run.arrived(Arrival::End)?,
                        _ => run.arrived(Arrival::Failed(wire::error(&head)?))?,
                    }
                }
                // Not counted: the traffic of a run is what the run sent.
                Kind::Idle => {}
            }
        }
    }

    /// Passes a control on: to any matching tap first, then to the engine's queue before a run, or to the run
    /// afterwards. `run` is the run once this task has seen it.
    fn control(&self, run: &mut Option<Run>, control: Control) -> std::result::Result<(), Ended> {
        let tapped = {
            let mut inward = lock(&self.inward);
            if let Some(tap) = &inward.tap
                && control.text.starts_with(tap.prefix)
            {
                Some(tap.on_control.clone())
            } else if run.is_none() {
                match &mut inward.mode {
                    Mode::Before { controls, .. } => {
                        controls.push_back(control);
                        self.changed.notify_all();
                        return Ok(());
                    }
                    Mode::Run(taken) => {
                        *run = Some(taken.clone());
                        None
                    }
                }
            } else {
                None
            }
        };
        if let Some(on_control) = tapped {
            on_control(control);
            return Ok(());
        }
        match run.as_ref() {
            Some(run) => run.control(control),
            None => Err(Ended::Here),
        }
    }

    /// The run that has the connection, once there is one. Until then [`Connection::receive`] is told that the task
    /// that reads is at a frame of the run.
    async fn run(&self, known: &mut Option<Run>) -> Run {
        loop {
            if let Some(run) = known.as_ref() {
                return run.clone();
            }
            // Made before the look at the mode, so that a run which takes the connection right after it wakes this.
            let taken_over = self.taken_over.notified();
            {
                let mut inward = lock(&self.inward);
                match &mut inward.mode {
                    Mode::Run(run) => {
                        *known = Some(run.clone());
                        continue;
                    }
                    Mode::Before { at_run, .. } => *at_run = true,
                }
            }
            self.changed.notify_all();
            taken_over.await;
        }
    }
}

/// An authenticated stream of frames to one other process. Before the run, the engine talks on it with
/// [`send`](Connection::send), [`post`](Connection::post) and [`receive`](Connection::receive); for the run it hands it to
/// [`Links::start`](crate::Links::start). Dropping it closes the connection at once: what the other side has sent
/// and this side has not read is lost.
///
/// None of the calls that wait may be made where a control is handed over
/// ([`LinksConfig::on_control`](crate::LinksConfig::on_control)); the crate's documentation says why.
pub struct Connection {
    link: Arc<Link>,
}

impl Connection {
    pub(crate) fn new(link: Arc<Link>) -> Connection {
        Connection { link }
    }

    /// The connection, for a run that takes it over.
    pub(crate) fn hand_over(self) -> Arc<Link> {
        self.link.adopted.store(true, SeqCst);
        self.link.clone()
    }

    /// The other end as `host:port`, as it was dialed or as it was accepted, for messages.
    pub fn peer(&self) -> &str {
        self.link.peer()
    }

    /// Whether the connection has ended. Controls that arrived before may still be there for
    /// [`receive`](Connection::receive).
    pub fn has_ended(&self) -> bool {
        self.link.has_ended()
    }

    /// Puts a control in line behind those that were sent before, and does not wait. That it cannot be written is found
    /// by the next call that needs the connection. An error of kind `Lost` if the connection has ended already.
    pub fn post(&self, control: Control) -> Result<()> {
        match self.link.push(Out::Control { control, written: None }) {
            true => Ok(()),
            false => Err(self.link.lost()),
        }
    }

    /// As [`post`](Connection::post), and drops `held` when the control is written or never will be: for whoever may
    /// have only so many bytes in line. It is dropped on any thread, so its drop must not wait.
    pub fn post_held(&self, control: Control, held: Box<dyn Send>) -> Result<()> {
        match self.link.push(Out::Control { control, written: Some(Box::new(move || drop(held))) }) {
            true => Ok(()),
            false => Err(self.link.lost()),
        }
    }

    /// Returns a lightweight handle for posting control frames onto this connection without keeping it alive.
    pub fn control_sender(&self) -> ControlSender {
        ControlSender { link: Arc::downgrade(&self.link) }
    }

    /// Intercepts incoming `Control` frames whose text starts with `prefix`, delivering them directly to `on_control`
    /// instead of queueing them for [`Connection::receive`] or `Links`. Calls `on_end` once if the connection ends
    /// while the tap is installed.
    pub fn set_control_tap(
        &self,
        prefix: &'static str,
        on_control: Arc<dyn Fn(Control) + Send + Sync>,
        on_end: Arc<dyn Fn() + Send + Sync>,
    ) {
        let (drained, already_ended) = {
            let mut inward = lock(&self.link.inward);
            let mut drained = vec![];
            if let Mode::Before { controls, .. } = &mut inward.mode {
                let mut kept = VecDeque::with_capacity(controls.len());
                for control in controls.drain(..) {
                    if control.text.starts_with(prefix) {
                        drained.push(control);
                    } else {
                        kept.push_back(control);
                    }
                }
                *controls = kept;
            }
            let ended = inward.ended.is_some();
            if !ended {
                inward.tap = Some(ControlTap { prefix, on_control: on_control.clone(), on_end: on_end.clone() });
            }
            (drained, ended)
        };
        for control in drained {
            on_control(control);
        }
        if already_ended {
            on_end();
        }
    }

    /// Closes the connection as a drop does, while others still use it: a call that waits on it returns at once.
    pub fn close(&self) {
        self.link.end(Ended::Here);
    }

    /// Sends a control and waits until it is written. That says nothing about whether the other side has read it.
    ///
    /// An error of kind `Lost` if the connection has ended, and if no byte could be written for 30 seconds, which
    /// is found within 60: the connection is then closed, because the other side no longer reads. A connection
    /// that ended because what arrived was no frame returns that fault instead, with the peer in front and its own
    /// kind: `Invalid` for a listener that expects the handshake of a secret that this side does not have.
    pub fn send(&self, control: &Control) -> Result<()> {
        not_on_net_thread("Connection::send")?;
        let (written, wait) = bounded(1);
        let tell = Box::new(move || {
            let _ = written.send(());
        });
        if !self.link.push(Out::Control { control: control.clone(), written: Some(tell) }) {
            return Err(self.link.lost());
        }
        let mut seen = self.link.written.load(SeqCst);
        loop {
            match wait.recv_timeout(STALL) {
                Ok(()) => return Ok(()),
                Err(RecvTimeoutError::Disconnected) => return Err(self.link.lost()),
                Err(RecvTimeoutError::Timeout) => {
                    let now = self.link.written.load(SeqCst);
                    if now == seen {
                        self.link.end(Ended::Broken(format!("no byte could be written for {} s", STALL.as_secs())));
                        return Err(self.link.lost());
                    }
                    seen = now;
                }
            }
        }
    }

    /// The next control, or `None` if none arrives within `patience`.
    ///
    /// A closed connection is an error of kind `Lost`, `{peer} closed the connection`, once the controls that
    /// arrived before are returned. It is an internal error if the other side has begun to send frames of the run:
    /// no control can follow them before [`Links::start`](crate::Links::start) has this connection.
    pub fn receive(&self, patience: Duration) -> Result<Option<Control>> {
        not_on_net_thread("Connection::receive")?;
        let deadline = until(patience);
        let mut inward = lock(&self.link.inward);
        loop {
            if let Mode::Before { controls, at_run } = &mut inward.mode {
                if let Some(control) = controls.pop_front() {
                    return Ok(Some(control));
                }
                if *at_run {
                    let peer = self.link.peer();
                    return Err(Error::internal(format!("{peer} sends frames of the run, and no run has begun here")));
                }
            }
            if inward.ended.is_some() {
                drop(inward);
                return Err(self.link.lost());
            }
            let patience = remaining(deadline);
            if patience.is_zero() {
                return Ok(None);
            }
            inward = self.link.changed.wait_timeout(inward, patience).unwrap_or_else(PoisonError::into_inner).0;
        }
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        if !self.link.adopted.load(SeqCst) {
            self.link.end(Ended::Here);
        }
    }
}

/// Weak handle for posting `Control` frames (such as multiplexed cache words) onto an existing [`Connection`] without
/// preventing the link from shutting down.
#[derive(Clone)]
pub struct ControlSender {
    link: Weak<Link>,
}

impl ControlSender {
    /// Puts a control in line behind those that were sent before, dropping `held` when written or abandoned.
    pub fn post_held(&self, control: Control, held: Box<dyn Send>) -> Result<()> {
        let link = self.link.upgrade().ok_or_else(|| Error::lost("connection is closed"))?;
        match link.push(Out::Control { control, written: Some(Box::new(move || drop(held))) }) {
            true => Ok(()),
            false => Err(link.lost()),
        }
    }

    /// Removes any installed control tap on the underlying connection.
    pub fn clear_tap(&self) {
        if let Some(link) = self.link.upgrade() {
            lock(&link.inward).tap = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use tokio::io::{DuplexStream, duplex};
    use tokio::runtime::Builder;

    use super::*;

    /// One end of a connection in memory that says whether its writing direction was shut, which is where a stream
    /// with TLS sends its closing message. The other end reads the same end of the bytes whether this one is shut
    /// or dropped, so only this tells the two apart.
    struct Watched {
        inner: DuplexStream,
        is_shut: Arc<AtomicBool>,
    }

    impl AsyncRead for Watched {
        fn poll_read(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &mut ReadBuf<'_>) -> Poll<io::Result<()>> {
            Pin::new(&mut self.inner).poll_read(cx, buf)
        }
    }

    impl AsyncWrite for Watched {
        fn poll_write(mut self: Pin<&mut Self>, cx: &mut Context<'_>, bytes: &[u8]) -> Poll<io::Result<usize>> {
            Pin::new(&mut self.inner).poll_write(cx, bytes)
        }

        fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
            Pin::new(&mut self.inner).poll_flush(cx)
        }

        fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
            self.is_shut.store(true, SeqCst);
            Pin::new(&mut self.inner).poll_shutdown(cx)
        }
    }

    #[test]
    fn the_side_that_closes_second_shuts_its_direction_before_its_link_ends() {
        let runtime = Builder::new_current_thread().enable_time().build().expect("a runtime");
        runtime.block_on(async {
            let (near, far) = duplex(1 << 16);
            let is_shut = Arc::new(AtomicBool::new(false));
            let near: Stream = Box::new(near);
            let far: Stream = Box::new(Watched { inner: far, is_shut: is_shut.clone() });
            let start = |stream: Stream, peer: &str| {
                let (reader, writer) = split(stream, SILENCE);
                Link::start(reader, writer, peer.to_string(), None, IDLE_TIME)
            };
            let (first, second) = (start(near, "second"), start(far, "first"));

            first.shut();
            let both_ended = async {
                while !(first.has_ended() && second.has_ended()) {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            };
            timeout(Duration::from_secs(10), both_ended).await.expect("both links end");
            assert!(is_shut.load(SeqCst), "the side that closed second dropped its stream and did not shut it");
            let causes = [&first, &second].map(|link| lock(&link.inward).ended.clone());
            assert!(causes.iter().all(|cause| matches!(cause, Some(Ended::Closed))), "{causes:?}");
        });
    }
}
