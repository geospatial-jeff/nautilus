//! The connections of one run in one process: the run's way out to the other processes, and what feeds its way in.
//!
//! The run sends through [`Links`] (`Peers`), and what the tasks that read the connections get from the other
//! processes is handed to the run (`Inbound`).
//!
//! What must not be broken here:
//!
//! - **Every call into `Inbound` is made behind one lock, `way_in`.** The lock puts what all connections bring into
//!   one order, which is also the order in which everything that arrived before the run attached is delivered. And
//!   `Peers::close` takes it, so that no call is under way when it returns and none follows.
//! - **Nothing that the run calls takes that lock:** neither `Peers::send`, `closed`, `done` and `failed` nor the
//!   `taken` of a payload. The run calls them from inside a call into `Inbound`, on the same thread. They put
//!   something in line and return.
//! - **Room is taken before the body of a payload is read, and given back when the run calls or drops the payload's
//!   `taken`.** So what has arrived and is not taken in never exceeds the room, whether the run has attached or not.
//! - **A `Held` goes when the other process says that it has taken the payload in, or at `Peers::close`,** and not
//!   when the frame is written: what the reader of this process paid stays paid for as long as the payload lies
//!   anywhere between the two runs.
//! - **A link does not keep `Links` alive.** The run and the engine hold it, and the connections end with it.
//!
//! A connection that ends fails the run, unless the run is over here or the run no longer needs the process at the
//! other end. It needs a process without sinks until that process has said `Done`: by then it has also said `Taken`
//! for everything it was sent. It needs the process with the sinks until that process has said `End`. And it needs
//! no process that has said `Failed`.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use crossbeam_channel::{Receiver, bounded};
use nautilus_core::telemetry::{PeerRecorder, TransportRecorder};
use nautilus_core::{Error, ErrorKind, Payload, Result, To};
use nautilus_runtime::{Held, Inbound, Peers};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::link::{Connection, Ended, Link, Meter, Out};
use crate::wire::{self, Control};
use crate::{Net, lock, on_net_thread, until};

/// What [`Links::control_written`] returns, under a name for whoever keeps it: a receiver of `crossbeam-channel`.
pub type Written = Receiver<()>;

/// What [`Links`] needs to know of the run.
pub struct LinksConfig {
    /// This process.
    pub process: usize,
    /// One name per process of the run, for messages and for the label `peer` of the figures.
    pub names: Vec<String>,
    /// `connections[p]` is the connection to process p; `None` at `process`.
    pub connections: Vec<Option<Connection>>,
    /// Bytes of payloads that may have arrived here and not been taken in. A payload is read from its connection
    /// when it fits into what is left, or when nothing is held.
    pub room: u64,
    /// `None` if the run records nothing.
    pub recorder: Option<Arc<TransportRecorder>>,
    /// Called for every control that arrives during the run, with the process it came from: on a thread of the
    /// net, or inside [`Links::start`] for a control that arrived before it. Must not wait, and must not hold the
    /// `Links` other than weakly, which would keep the connections open for ever.
    pub on_control: Box<dyn Fn(usize, Control) + Send + Sync>,
}

/// The room of [`LinksConfig::room`], which all connections of the process share.
#[derive(Clone)]
pub(crate) struct Room {
    free: Arc<Semaphore>,
    /// Bytes that one permit stands for. More than one only if the room has more bytes than a semaphore counts.
    unit: u64,
    /// The permits of the empty room.
    all: u32,
}

/// A part of the room. Dropping it gives it back.
pub(crate) struct Space {
    _permit: Option<OwnedSemaphorePermit>,
}

impl Room {
    fn new(bytes: u64) -> Room {
        let most = Semaphore::MAX_PERMITS.min(u32::MAX as usize) as u64;
        let unit = bytes.div_ceil(most).max(1);
        let all = (bytes / unit).clamp(1, most) as u32;
        Room { free: Arc::new(Semaphore::new(all as usize)), unit, all }
    }

    /// Waits until a payload of `bytes` fits into what is left, and takes that. A payload that is larger than the
    /// room takes all of it, and so waits until nothing is held. Those that wait are served in their order, so a
    /// large payload is not passed by small ones for ever. `None` once the room is closed.
    pub(crate) async fn take(&self, bytes: u64) -> Option<Space> {
        if bytes == 0 {
            return (!self.free.is_closed()).then_some(Space { _permit: None });
        }
        let permits = bytes.div_ceil(self.unit).min(self.all as u64) as u32;
        let permit = self.free.clone().acquire_many_owned(permits).await.ok()?;
        Some(Space { _permit: Some(permit) })
    }

    /// Lets go whoever waits for room, when the run takes nothing in any more.
    fn close(&self) {
        self.free.close();
    }
}

/// What a connection brings to the run.
pub(crate) enum Arrival {
    Payload {
        to: To,
        output: usize,
        payload: Payload,
        /// The room that the payload takes until the run has taken it in.
        space: Space,
        /// Its number, by which the sender is told that it was taken in.
        seq: u64,
    },
    Closed,
    Done,
    Failed(Error),
    End,
    /// The connection has ended, or it brought what the run cannot go on with.
    Gone(Error),
}

/// The run as the tasks of one connection see it.
#[derive(Clone)]
pub(crate) struct Run {
    links: Weak<Links>,
    /// The process at the other end of the connection.
    process: usize,
    room: Room,
}

impl Run {
    pub(crate) fn room(&self) -> &Room {
        &self.room
    }

    /// The links, or the word that this side has closed the connection: nobody holds the links any more.
    fn links(&self) -> std::result::Result<Arc<Links>, Ended> {
        self.links.upgrade().ok_or(Ended::Here)
    }

    pub(crate) fn control(&self, control: Control) -> std::result::Result<(), Ended> {
        (self.links()?.on_control)(self.process, control);
        Ok(())
    }

    pub(crate) fn arrived(&self, arrival: Arrival) -> std::result::Result<(), Ended> {
        self.links()?.arrived(self.process, arrival);
        Ok(())
    }

    /// The other process has taken in the payload with the number `seq`.
    pub(crate) fn taken(&self, seq: u64) -> std::result::Result<(), Ended> {
        self.links()?.taken(self.process, seq);
        Ok(())
    }

    /// The connection has ended.
    pub(crate) fn gone(&self, cause: Ended) {
        if let Some(links) = self.links.upgrade() {
            links.gone(self.process, cause);
        }
    }
}

/// Where what the connections bring goes.
enum WayIn {
    /// The run has not attached. What arrives is kept in its order; its payloads hold their room.
    Waiting(VecDeque<(usize, Arrival)>),
    Open(Inbound),
    /// The run is over.
    Closed,
}

/// What this process has sent one other.
#[derive(Default)]
struct Sent {
    /// The number of the next payload.
    next: u64,
    /// Per payload that the other process has not taken in: what the reader paid for it, and its bytes in
    /// `waiting_bytes`.
    held: HashMap<u64, (Held, u64)>,
    /// The run is over: nothing more is held.
    closed: bool,
}

/// The connections of one run in one process: the runtime's way out (`Peers`) and the feeder of its way in.
pub struct Links {
    process: usize,
    names: Vec<String>,
    /// Per process its connection; `None` at `process`.
    links: Vec<Option<Arc<Link>>>,
    sent: Vec<Mutex<Sent>>,
    /// Per process whether the run no longer needs it, see the top of this file.
    over: Vec<AtomicBool>,
    room: Room,
    way_in: Mutex<WayIn>,
    recorder: Option<Arc<TransportRecorder>>,
    on_control: Box<dyn Fn(usize, Control) + Send + Sync>,
    /// `Failed` is in line for the others.
    has_failed: AtomicBool,
    /// `Peers::close` was called.
    is_closed: AtomicBool,
    /// `shutdown` was called.
    is_down: AtomicBool,
}

impl Links {
    /// Puts a run on its connections, which must be those of `net`. From now on what the other processes send is
    /// read, as far as the room allows, and kept for the run.
    pub fn start(_net: &Net, config: LinksConfig) -> Arc<Links> {
        let LinksConfig { process, names, connections, room, recorder, on_control } = config;
        let links: Vec<_> = connections.into_iter().map(|connection| connection.map(Connection::hand_over)).collect();
        let all = Arc::new(Links {
            process,
            names,
            sent: links.iter().map(|_| Mutex::default()).collect(),
            over: links.iter().map(|_| AtomicBool::new(false)).collect(),
            links,
            room: Room::new(room),
            way_in: Mutex::new(WayIn::Waiting(VecDeque::new())),
            recorder,
            on_control,
            has_failed: AtomicBool::new(false),
            is_closed: AtomicBool::new(false),
            is_down: AtomicBool::new(false),
        });
        for (process, link) in all.links.iter().enumerate() {
            let Some(link) = link else { continue };
            let run = Run { links: Arc::downgrade(&all), process, room: all.room.clone() };
            let meter = all.recorder.clone().map(|recorder| Meter { recorder, process });
            if let Some(cause) = link.adopt(run, meter, |control| (all.on_control)(process, control)) {
                all.gone(process, cause);
            }
        }
        all
    }

    /// Gives the run's way in. Payloads and words that arrived earlier were held back and are delivered now, in
    /// their order, and a connection that ended earlier fails the run now. Pass
    /// `Box::new(move |inbound| links.attach(inbound))` as `Remote::attach`.
    pub fn attach(&self, inbound: Inbound) {
        let mut way_in = lock(&self.way_in);
        let WayIn::Waiting(held_back) = &mut *way_in else { return };
        for (process, arrival) in std::mem::take(held_back) {
            self.hand(&inbound, process, arrival);
        }
        *way_in = WayIn::Open(inbound);
    }

    /// Puts a control in line for a process, behind what was sent to it before. Never waits. Works before `attach`
    /// and after `Peers::close`, until [`shutdown`](Links::shutdown). An error if the connection to the process has
    /// ended; that the control is in line does not say that it will arrive.
    pub fn control(&self, process: usize, control: Control) -> Result<()> {
        self.put_in_line(process, control, None)
    }

    /// As [`control`](Links::control), and returns what tells when the control is written. For whoever sends a
    /// control again and again of which only the newest is of use: it leaves one out while the last is not
    /// written, so that they do not collect in the line to a process that does not read.
    ///
    /// The receiver gets one `()` when the system has taken the bytes of the control, which does not say that the
    /// other process has read them. Until then `try_recv` fails with an error whose `is_empty()` is true. Its
    /// `is_disconnected()` is true if the control will never be written, because the connection has ended or can
    /// no longer be written, and after the `()` has been taken.
    pub fn control_written(&self, process: usize, control: Control) -> Result<Written> {
        let (written, wait) = bounded(1);
        let tell = Box::new(move || {
            let _ = written.send(());
        });
        self.put_in_line(process, control, Some(tell))?;
        Ok(wait)
    }

    fn put_in_line(&self, process: usize, control: Control, written: Option<Box<dyn FnOnce() + Send>>) -> Result<()> {
        let Some(Some(link)) = self.links.get(process) else {
            return Err(Error::internal(format!("process {process} is not another process of this run")));
        };
        if link.push(Out::Control { control, written }) {
            return Ok(());
        }
        match self.is_down.load(SeqCst) {
            true => Err(Error::internal("the connections of the run are shut down")),
            false => Err(Error::lost(format!("{} is gone", self.name(process)))),
        }
    }

    /// Whether the connection to `process` has ended, for whatever reason. `false` for a process to which this one
    /// has no connection: itself, and a number that the run does not have.
    ///
    /// For whoever waits for a control and has to stop waiting when it cannot come any more. A control that the
    /// other process wrote before it closed is handed to [`LinksConfig::on_control`] before this turns `true`,
    /// unless the connection broke or was ended from this side first. So look for the control once more after
    /// this says `true`.
    pub fn has_ended(&self, process: usize) -> bool {
        matches!(self.links.get(process), Some(Some(link)) if link.has_ended())
    }

    /// For the process that has the sinks only: tells every other process that the outputs are complete, which
    /// ends its run.
    pub fn end(&self) {
        self.tell(|| Out::End);
    }

    /// Closes all connections. What is in line is written first, except payloads, which nobody takes in any more,
    /// and each connection is then read until its other side has closed too, so that the other side loses nothing
    /// of what was written. The other side closes when it has read that this one did, whether or not it calls
    /// `shutdown` itself. Returns when all are closed, and after `patience` at the latest: what is not written
    /// by then is dropped. On a thread of the net it closes at once, without writing.
    ///
    /// The run should be over here. One that is not loses its connections and is not told.
    pub fn shutdown(&self, patience: Duration) {
        let deadline = until(patience);
        self.is_down.store(true, SeqCst);
        // Whoever reads for a run that never came to its end here would wait for room that nobody gives back.
        self.close();
        self.others().for_each(|link| link.shut());
        // The tasks that write and read run on the threads of the net, so one of those cannot wait for them.
        if !on_net_thread() {
            self.others().for_each(|link| link.wait_ended(deadline));
        }
        self.others().for_each(|link| link.end(Ended::Here));
    }

    fn others(&self) -> impl Iterator<Item = &Arc<Link>> {
        self.links.iter().flatten()
    }

    fn tell(&self, word: impl Fn() -> Out) {
        self.others().for_each(|link| {
            link.push(word());
        });
    }

    fn name(&self, process: usize) -> String {
        self.names.get(process).cloned().unwrap_or_else(|| format!("process {process}"))
    }

    fn meter(&self, process: usize) -> Option<&PeerRecorder> {
        self.recorder.as_ref()?.peers.get(process)
    }

    /// Takes what a connection brings, in the order in which the connections bring it.
    pub(crate) fn arrived(&self, process: usize, arrival: Arrival) {
        let arrival = match arrival {
            Arrival::End if process != 0 => Arrival::Gone(Error::internal(format!(
                "{} said that the outputs are complete, which only the process with the sinks says",
                self.name(process)
            ))),
            arrival => arrival,
        };
        let is_over = match &arrival {
            Arrival::Failed(_) | Arrival::End => true,
            // The process with the sinks does not say this. If it did, the run would still wait for its `End`.
            Arrival::Done => process != 0,
            Arrival::Payload { .. } | Arrival::Closed | Arrival::Gone(_) => false,
        };
        if let Some(over) = self.over.get(process).filter(|_| is_over) {
            over.store(true, SeqCst);
        }
        let mut way_in = lock(&self.way_in);
        match &mut *way_in {
            WayIn::Waiting(held_back) => held_back.push_back((process, arrival)),
            WayIn::Open(inbound) => self.hand(inbound, process, arrival),
            WayIn::Closed => {}
        }
    }

    /// Hands one arrival to the run. Called behind `way_in`.
    fn hand(&self, inbound: &Inbound, process: usize, arrival: Arrival) {
        match arrival {
            Arrival::Payload { to, output, payload, space, seq } => {
                let link = self.links.get(process).cloned().flatten();
                // Called or dropped by the run on any thread, also inside `deliver`. Either gives the room back; a
                // call tells the sender as well.
                let taken = move || {
                    drop(space);
                    if let Some(link) = link {
                        link.push(Out::Taken(seq));
                    }
                };
                match inbound.deliver(to, output, payload, taken) {
                    // The run is over or has failed, and needs the payload no more.
                    Ok(()) | Err(Error { kind: ErrorKind::Cancelled, .. }) => {}
                    // No instance was there to take it. Every process is to learn that the run cannot be right.
                    Err(error) => inbound.fail(error.at(self.name(process)), true),
                }
            }
            Arrival::Closed => inbound.closed(),
            Arrival::Done => inbound.done(),
            // The process that failed has told the others itself.
            Arrival::Failed(error) => inbound.fail(error.at(self.name(process)), false),
            Arrival::End => inbound.end(),
            Arrival::Gone(error) => inbound.fail(error, true),
        }
    }

    /// The other process has taken in the payload with the number `seq`: what was paid for it is given back.
    pub(crate) fn taken(&self, process: usize, seq: u64) {
        let Some(sent) = self.sent.get(process) else { return };
        let held = lock(sent).held.remove(&seq);
        if let Some((held, bytes)) = held {
            if let Some(meter) = self.meter(process) {
                meter.waiting_bytes.sub(bytes);
            }
            // Not behind the lock: the bytes go back to the run, which wakes its reader.
            drop(held);
        }
    }

    /// The connection to `process` has ended. Fails the run with an error of kind `Lost` that names the process,
    /// unless the run no longer needs the process or is over here.
    pub(crate) fn gone(&self, process: usize, cause: Ended) {
        if self.is_closed.load(SeqCst) || self.is_down.load(SeqCst) {
            return;
        }
        let name = self.name(process);
        let is_over = self.over.get(process).is_some_and(|over| over.load(SeqCst));
        let error = match cause {
            Ended::Fault(error) => error.at(name),
            _ if is_over => return,
            Ended::Closed => Error::lost(format!("{name} is gone: {}", self.why_gone(process, None))),
            Ended::Broken(cause) => Error::lost(format!("{name} is gone: {}", self.why_gone(process, Some(&cause)))),
            // The threads of the net have ended under a run that still needs them.
            Ended::Here => Error::lost(format!("{name} is gone: this process has closed the connection")),
        };
        self.arrived(process, Arrival::Gone(error));
    }

    /// What is known of a connection that ended. Where the process with the sinks loses a daemon, the words are
    /// those of the Python engine on the branch `main`, which numbers the daemons from 0.
    fn why_gone(&self, process: usize, broken: Option<&str>) -> String {
        match (self.process, process.checked_sub(1), broken) {
            (0, Some(worker), None) => format!("worker {worker} control connection closed before reporting Done"),
            (0, Some(worker), Some(cause)) => {
                format!("worker {worker} control connection closed before reporting Done ({cause})")
            }
            (_, _, None) => "it closed the connection".to_string(),
            (_, _, Some(cause)) => cause.to_string(),
        }
    }
}

impl Peers for Links {
    fn send(&self, process: usize, to: To, output: usize, payload: Payload, held: Held) -> Result<()> {
        wire::check_crosses(&payload)?;
        let (Some(Some(link)), Some(sent)) = (self.links.get(process), self.sent.get(process)) else {
            return Err(Error::internal(format!("process {process} is not another process of this run")));
        };
        let bytes = payload.bytes();
        let seq = {
            let mut sent = lock(sent);
            if sent.closed {
                return Err(Error::cancelled("the run is over"));
            }
            let seq = sent.next;
            sent.next += 1;
            sent.held.insert(seq, (held, bytes));
            // Behind the lock, so that the gauge is raised before whoever takes the entry out lowers it.
            if let Some(meter) = self.meter(process) {
                meter.waiting_bytes.add(bytes);
            }
            seq
        };
        if link.push(Out::Payload { seq, to, output, payload }) {
            return Ok(());
        }
        // The connection has ended, so nobody will say that the payload was taken in.
        self.taken(process, seq);
        Err(Error::lost(format!("{} is gone", self.name(process))))
    }

    fn closed(&self) {
        self.tell(|| Out::Closed);
    }

    fn done(&self) {
        self.tell(|| Out::Done);
    }

    fn failed(&self, error: &Error) {
        if self.has_failed.swap(true, SeqCst) {
            return;
        }
        for link in self.others() {
            // Nobody needs the payloads of a run that has failed, and the word should not wait behind them.
            link.drop_payloads();
            link.push(Out::Failed(error.clone()));
        }
    }

    fn close(&self) {
        self.is_closed.store(true, SeqCst);
        for (process, sent) in self.sent.iter().enumerate() {
            let held = {
                let mut sent = lock(sent);
                sent.closed = true;
                std::mem::take(&mut sent.held)
            };
            let bytes: u64 = held.values().map(|(_, bytes)| *bytes).sum();
            if let Some(meter) = self.meter(process).filter(|_| bytes > 0) {
                meter.waiting_bytes.sub(bytes);
            }
            // Not behind the lock, as in `taken`.
            drop(held);
        }
        self.others().for_each(|link| link.drop_payloads());
        // Whoever reads then no longer waits for room; it drops the payloads and comes to the controls behind them.
        self.room.close();
        // Waits here for a call into `Inbound` that is under way.
        *lock(&self.way_in) = WayIn::Closed;
    }
}

impl Drop for Links {
    fn drop(&mut self) {
        self.room.close();
        self.others().for_each(|link| link.end(Ended::Here));
    }
}
