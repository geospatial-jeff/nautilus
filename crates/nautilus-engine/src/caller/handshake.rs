//! Initial caller-to-daemon greeting (`Hello` / `Welcome`) on parallel dial threads.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::thread::Builder;
use std::time::{Duration, Instant};

use nautilus_core::{Error, ErrorKind, Result};
use nautilus_net::{Connection, Net};

use crate::LOOK;
use crate::protocol::{self, Message, VERSION};

use super::{DIAL_PATIENCE, unexpected};

/// How long a daemon may take to answer the first message. It answers before it plans anything, so one that takes
/// longer does not work.
const WELCOME_PATIENCE: Duration = Duration::from_secs(30);

/// Whether a host names no specific machine (empty, whitespace, or unspecified IP such as `0.0.0.0` or `::`).
fn is_non_routable(host: &str) -> bool {
    host.is_empty() || host.trim() != host || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_unspecified())
}

/// What a daemon brings to a run, from its [`Message::Welcome`].
pub(super) struct Welcomed {
    pub(super) threads: usize,
    pub(super) memory: u64,
    /// Where the other daemons dial it.
    pub(super) host: String,
    pub(super) port: u16,
}

impl Welcomed {
    /// What the daemon is called from now on, in messages and in the figures.
    pub(super) fn name(&self, worker: usize) -> String {
        format!("worker-{worker}@{}", self.host)
    }
}

/// The first words with the daemons, each on a thread of its own, so that the calling thread can leave one that does not
/// answer.
///
/// A thread dials, says hello, and hands over the connection with what the daemon brings. After this is dropped, a
/// thread that waits for the daemon ends at its next look, and one that dials when the dial is over, which
/// [`Net::dial`] bounds at [`DIAL_PATIENCE`] and 20 seconds. Each drops its connection as it ends.
pub(super) struct Start {
    /// What each thread has reached, with the worker that it is for.
    greeted: Receiver<(usize, Result<(Welcomed, Connection)>)>,
    workers: usize,
    abandoned: Arc<AtomicBool>,
}

impl Start {
    /// Starts to talk to every daemon of the roster.
    pub(super) fn dial(net: &Arc<Net>, daemons: &[(String, u16)], run: &str) -> Result<Start> {
        let (tell, greeted) = channel();
        let start = Start { greeted, workers: daemons.len(), abandoned: Arc::default() };
        for (worker, (host, port)) in daemons.iter().enumerate() {
            let talk = Talk {
                net: net.clone(),
                worker,
                host: host.clone(),
                port: *port,
                run: run.to_string(),
                abandoned: start.abandoned.clone(),
            };
            let tell = tell.clone();
            // Nobody listens any more if the caller has given up.
            let greet = move || drop(tell.send((worker, talk.greet())));
            Builder::new().name("nautilus-start".into()).spawn(greet)?;
        }
        Ok(start)
    }

    /// Waits until every daemon has taken part, and returns what each brings and the connection to it, in the order of
    /// the roster. The first error is that of this. `cancel` is called every [`LOOK`].
    pub(super) fn welcomes(self, cancel: &mut dyn FnMut() -> bool) -> Result<Vec<(Welcomed, Connection)>> {
        let mut welcomes: Vec<_> = (0..self.workers).map(|_| None).collect();
        while welcomes.iter().any(Option::is_none) {
            // The threads themselves give up a daemon that does not answer.
            match self.greeted.recv_timeout(LOOK) {
                Ok((worker, greeted)) => welcomes[worker] = Some(greeted?),
                Err(RecvTimeoutError::Timeout) if cancel() => return Err(Error::cancelled("the run was cancelled")),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(Error::internal("a conversation with a daemon ended without a word"));
                }
            }
        }
        Ok(welcomes.into_iter().flatten().collect())
    }
}

impl Drop for Start {
    fn drop(&mut self) {
        self.abandoned.store(true, SeqCst);
    }
}

/// One conversation of a [`Start`], with the daemon at `host` and `port`.
struct Talk {
    net: Arc<Net>,
    /// The place of the daemon in the roster.
    worker: usize,
    host: String,
    port: u16,
    run: String,
    /// Set when the caller has given up the start of the run.
    abandoned: Arc<AtomicBool>,
}

impl Talk {
    /// Dials the daemon and asks it to take part.
    fn greet(&self) -> Result<(Welcomed, Connection)> {
        let connection = self.net.dial(&self.host, self.port, DIAL_PATIENCE)?;
        // Before the hello, with which the daemon would keep itself for a run that is not to be.
        if self.abandoned.load(SeqCst) {
            return Err(Error::cancelled("the run was cancelled"));
        }
        let name = format!("worker {} at {}:{}", self.worker, self.host, self.port);
        let hello = Message::Hello { version: VERSION.to_string(), run: self.run.clone() };
        connection.send(&hello.control()).map_err(|error| self.closed(error))?;
        match self.answer(&connection, &name)? {
            Message::Welcome { version, .. } if version != VERSION => Err(Error::invalid(format!(
                "{name} runs nautilus {version}, and this process {VERSION}: all processes of a run must have the \
                 same version"
            ))),
            Message::Welcome { host, .. } if is_non_routable(&host) => Err(Error::invalid(format!(
                "worker {} advertised non-routable host '{host}'; set a routable advertise host (its service/DNS \
                 name)",
                self.worker
            ))),
            Message::Welcome { threads, memory, host, port, .. } => {
                Ok((Welcomed { threads, memory, host, port }, connection))
            }
            other => Err(unexpected(&name, &other, "welcome")),
        }
    }

    /// The answer of the daemon to the hello. A refusal is returned as the error that it tells, with `name` in front.
    fn answer(&self, connection: &Connection, name: &str) -> Result<Message> {
        let start = Instant::now();
        loop {
            if self.abandoned.load(SeqCst) {
                return Err(Error::cancelled("the run was cancelled"));
            }
            match connection.receive(LOOK).map_err(|error| self.closed(error))? {
                Some(control) => {
                    return match Message::of(&control, name)? {
                        Message::Refuse { kind, message } => Err(protocol::refused(&kind, message).at(name)),
                        message => Ok(message),
                    };
                }
                None if start.elapsed() >= WELCOME_PATIENCE => {
                    let seconds = WELCOME_PATIENCE.as_secs();
                    return Err(Error::lost(format!("{name} did not answer within {seconds}s")));
                }
                None => {}
            }
        }
    }

    /// What the caller says of a daemon whose connection ends before the daemon takes part: an error of kind `Lost`
    /// that names the daemon by its place in the roster and by the address that was dialed, followed by what
    /// `nautilus_net` says of how the connection ended. Other errors stay as they are.
    fn closed(&self, error: Error) -> Error {
        match error.kind {
            ErrorKind::Lost | ErrorKind::Io => {
                Error::lost(format!("worker {} at {}:{}: {}", self.worker, self.host, self.port, error.message))
            }
            _ => error,
        }
    }
}
