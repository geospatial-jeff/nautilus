//! The connections of one process to the others of its run, from the job to the first read.
//!
//! What must not be broken here: **no call waits on one process alone.** While this process waits for a message, it
//! looks at the others too, because the one that is silent may be waiting for one that has failed, and only the latter
//! says why.

use std::time::{Duration, Instant};

use nautilus_core::{Error, ErrorKind, Result};
use nautilus_net::{Connection, Control};

use crate::LOOK;
use crate::protocol::{self, Message};

/// The patience for a connection that is only asked whether something has arrived.
pub(crate) const GLANCE: Duration = Duration::from_millis(1);

/// How long a daemon that has lost another waits for its caller to end the run. The other has told the caller what is
/// wrong, and a second error, which only says that it is gone, could arrive before that one.
const BLAME: Duration = Duration::from_secs(5);

/// One connection per other process. Dropping this closes them, by which the others learn that there is no run.
pub(crate) struct Connections {
    /// Of every process, for messages.
    names: Vec<String>,
    /// `None` at the place of this process, and of those that are not connected yet.
    each: Vec<Option<Connection>>,
}

impl Connections {
    /// `each` has one entry per name.
    pub(crate) fn new(names: Vec<String>, each: Vec<Option<Connection>>) -> Connections {
        Connections { names, each }
    }

    pub(crate) fn add(&mut self, process: usize, connection: Connection) {
        self.each[process] = Some(connection);
    }

    pub(crate) fn get(&self, process: usize) -> Result<&Connection> {
        let none = || Error::internal(format!("no connection to {}", self.names[process]));
        self.each[process].as_ref().ok_or_else(none)
    }

    pub(crate) fn name(&self, process: usize) -> &str {
        &self.names[process]
    }

    /// The connections, for the run.
    pub(crate) fn into_each(self) -> Vec<Option<Connection>> {
        self.each
    }

    /// The processes at the other ends.
    pub(crate) fn others(&self) -> Vec<usize> {
        (0..self.each.len()).filter(|&process| self.each[process].is_some()).collect()
    }

    /// Puts a control in line for every other process and does not wait. That a connection has ended is left to the
    /// next [`hear`](Connections::hear), because what the process said before, such as why it ended, is still to be
    /// heard.
    pub(crate) fn post(&self, control: &Control) {
        for connection in self.each.iter().flatten() {
            let _ = connection.post(control.clone());
        }
    }

    /// Waits for one message of each process in `from` and calls `take` with it. Returns with
    /// the first error: of `take`, of a process that refuses, with its name in front, or of kind `Lost` if a connection
    /// ends or nothing comes for `patience`. If another process has said something else than that one is lost, that is
    /// the error, because it is the cause. `stop` is asked at least every [`LOOK`], and an error of it ends the wait.
    pub(crate) fn hear(
        &self,
        from: &[usize],
        patience: Duration,
        stop: &mut dyn FnMut() -> Result<()>,
        take: &mut dyn FnMut(usize, Message) -> Result<()>,
    ) -> Result<()> {
        let mut missing = from.to_vec();
        let mut last = Instant::now();
        while !missing.is_empty() {
            let mut silent = vec![];
            for &process in &missing {
                let patience = if silent.is_empty() { LOOK } else { GLANCE };
                match self.next(process, patience) {
                    Ok(Some(message)) => {
                        take(process, message)?;
                        last = Instant::now();
                    }
                    Ok(None) => silent.push(process),
                    Err(error) => {
                        self.leave_to_the_caller(process, stop)?;
                        return Err(self.cause(error));
                    }
                }
                stop()?;
            }
            missing = silent;
            if let Some(&process) = missing.first()
                && last.elapsed() >= patience
            {
                let (name, seconds) = (&self.names[process], patience.as_secs());
                return Err(Error::lost(format!("{name} did not answer within {seconds}s")));
            }
        }
        Ok(())
    }

    fn next(&self, process: usize, patience: Duration) -> Result<Option<Message>> {
        let name = &self.names[process];
        let Some(control) = self.get(process)?.receive(patience).map_err(|error| error.at(name))? else {
            return Ok(None);
        };
        match Message::of(&control, name)? {
            Message::Refuse { kind, message } => Err(protocol::refused(&kind, message).at(name)),
            message => Ok(Some(message)),
        }
    }

    /// The error of a process that knows more than that another is lost, if one has arrived, and otherwise `error`.
    /// There is no run after this, so what else has arrived is thrown away.
    fn cause(&self, error: Error) -> Error {
        if error.kind != ErrorKind::Lost {
            return error;
        }
        let said = |process| {
            loop {
                match self.next(process, GLANCE) {
                    Ok(Some(_)) => {}
                    Ok(None) => return None,
                    Err(error) => return Some(error),
                }
            }
        };
        self.others().into_iter().filter_map(said).find(|error| error.kind != ErrorKind::Lost).unwrap_or(error)
    }

    /// See [`BLAME`]. Returns at once in the calling process, and if it is the caller that is lost.
    fn leave_to_the_caller(&self, lost: usize, stop: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        let Some(caller) = self.each[0].as_ref().filter(|_| lost != 0) else { return Ok(()) };
        let start = Instant::now();
        while start.elapsed() < BLAME && !caller.has_ended() {
            stop()?;
            std::thread::sleep(LOOK);
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use nautilus_net::{Net, Security};

    use super::*;

    const LONG: Duration = Duration::from_secs(60);

    /// The two ends of a connection on this machine, and the threads that serve it.
    pub(crate) fn pair() -> (Net, Connection, Connection) {
        let net = Net::new(Security::default()).unwrap();
        let listener = net.listen("127.0.0.1", 0).unwrap();
        let dialed = net.dial("127.0.0.1", listener.port(), LONG).unwrap();
        let accepted = listener.accept(LONG).unwrap().unwrap();
        (net, dialed, accepted)
    }

    fn ready() -> Control {
        Message::Ready.control()
    }

    fn heard(connections: &Connections, patience: Duration) -> Result<Vec<usize>> {
        let mut found = vec![];
        connections.hear(&connections.others(), patience, &mut || Ok(()), &mut |process, _| {
            found.push(process);
            Ok(())
        })?;
        Ok(found)
    }

    #[test]
    fn what_a_process_says_is_heard_whoever_else_is_silent() {
        let ((_first, to_a, a), (_second, to_b, b)) = (pair(), pair());
        let names = ["local", "a", "b"].map(String::from).to_vec();
        let connections = Connections::new(names, vec![None, Some(to_a), Some(to_b)]);
        b.post(ready()).unwrap();
        a.post(ready()).unwrap();
        let mut found = heard(&connections, LONG).unwrap();
        found.sort();
        assert_eq!(found, [1, 2]);

        // The first says nothing, and the second says what is wrong.
        b.post(Message::refuse(&Error::io("x.tif: 404")).control()).unwrap();
        let error = heard(&connections, LONG).unwrap_err();
        assert_eq!((error.kind, &*error.message), (ErrorKind::Io, "b: x.tif: 404"));

        b.post(ready()).unwrap();
        let error = heard(&connections, Duration::from_secs(1)).unwrap_err();
        assert_eq!((error.kind, &*error.message), (ErrorKind::Lost, "a did not answer within 1s"));
    }

    /// Both daemons have ended. The first knows only that it has lost the second, which has said why.
    #[test]
    fn the_cause_is_told_and_not_what_follows_from_it() {
        let ((_first, to_a, a), (_second, to_b, b)) = (pair(), pair());
        let names = ["local", "a", "b"].map(String::from).to_vec();
        let connections = Connections::new(names, vec![None, Some(to_a), Some(to_b)]);
        a.send(&Message::refuse(&Error::lost("b closed the connection")).control()).unwrap();
        b.send(&ready()).unwrap();
        b.send(&Message::refuse(&Error::io("x.tif: 404")).control()).unwrap();
        drop((a, b));
        while !connections.each.iter().flatten().all(Connection::has_ended) {
            std::thread::yield_now();
        }
        connections.post(&ready());
        let error = heard(&connections, LONG).unwrap_err();
        assert_eq!((error.kind, &*error.message), (ErrorKind::Io, "b: x.tif: 404"));
    }

    /// Daemon 1 loses daemon 2, which has told the caller why. It says nothing of it before the caller has gone.
    #[test]
    fn a_daemon_leaves_the_loss_of_another_to_the_caller() {
        let ((_first, own_caller, caller), (_second, own_other, other)) = (pair(), pair());
        let names = ["local", "a", "b"].map(String::from).to_vec();
        let connections = Connections::new(names, vec![Some(own_caller), None, Some(own_other)]);
        drop(other);
        let start = Instant::now();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(Duration::from_millis(500));
                drop(caller);
            });
            let error = connections.hear(&[2], LONG, &mut || Ok(()), &mut |_, _| Ok(())).unwrap_err();
            assert_eq!(error.kind, ErrorKind::Lost);
        });
        assert!(start.elapsed() >= Duration::from_millis(500) && start.elapsed() < BLAME, "{:?}", start.elapsed());
    }
}
