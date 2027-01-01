//! What the processes of a run say to each other outside the data path: the controls of its start and of its end.
//!
//! Each is one [`Message`], sent as JSON in the text of a [`Control`]. Only the constants of a [`Job`] are not JSON:
//! they travel beside it, in the bytes of the same control. On the connection between the calling process and one daemon
//! the messages follow each other in this order:
//!
//! | Who | Says | When |
//! |---|---|---|
//! | caller | [`Message::Hello`] | it has dialed |
//! | daemon | [`Message::Welcome`], or `Refuse` | at once |
//! | caller | [`Message::Job`] | every daemon takes part |
//! | caller | [`Message::Deal`] | it has divided the run |
//! | daemon | [`Message::Ready`], or `Refuse` | it has planned its part |
//! | caller | [`Message::Go`] | every daemon is ready |
//! | daemon | [`Message::Heartbeat`], repeated | its part of the run is under way |
//! | daemon | [`Message::Finished`] | its part of the run is over, well or not |
//!
//! Every other connection of a run begins with [`Message::Peer`]. What follows it are the payloads of the run or the
//! words of the caches (`nautilus_cache`), and no message of this module. That a run fails
//! (`nautilus_runtime::Peers::failed`), and that its outputs are complete (`nautilus_net::Links::end`), is said on
//! the data path, because both must keep their place among the payloads.
//!
//! What must not be broken here: **`Hello`, `Welcome` and `Refuse` keep their form in every version of the engine.**
//! They are what two different versions say to each other before one refuses the other, and a message that the other
//! cannot read would hide which versions they are.

use std::sync::Arc;

use bytes::Bytes;
use nautilus_core::{Error, ErrorKind, Result};
use nautilus_net::Control;
use serde::{Deserialize, Serialize};

use crate::deal::Deal;
use crate::figures::Figures;

/// The version of this engine. All processes of a run must have the same, because they must read a deal the same.
pub(crate) const VERSION: &str = env!("CARGO_PKG_VERSION");

/// One control. The module says who sends which, and when.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Message {
    /// The caller wants this daemon for a run.
    Hello {
        /// [`VERSION`] of the caller.
        version: String,
        /// A name that no other run has. A daemon tells by it the connections of this run from those of an earlier
        /// one that arrive late.
        run: String,
    },
    /// The daemon takes part, and this is what it brings.
    Welcome {
        /// [`VERSION`] of the daemon.
        version: String,
        /// Its compute threads, by which the caller deals the splits.
        threads: usize,
        /// Its memory limit in bytes.
        memory: u64,
        /// The cores that it may use.
        cores: usize,
        /// The host under which the other daemons reach its data listener.
        host: String,
        /// The port of that listener.
        port: u16,
    },
    /// What the daemon is to run. The constants of the plan are in the bytes of the control.
    Job(Job),
    /// The first control on every other connection of a run: who dialed, and what for.
    Peer {
        /// As in [`Message::Hello`].
        run: String,
        /// The process that dialed, counted as in [`Job::process`].
        process: usize,
        /// Whether the connection is for the caches of the two, and not for the run.
        cache: bool,
    },
    /// How the run is divided. All daemons get the same.
    Deal {
        deal: Deal,
        /// The version of each object that the caller has met, which every process must read.
        versions: Vec<(Arc<str>, Arc<str>)>,
    },
    /// The daemon can run its part: it has a plan, enough memory and a connection to every other daemon.
    Ready,
    /// The daemon does not take part. The caller fails with this error, the daemon's name in front.
    Refuse {
        /// The kind of the error, by name.
        kind: String,
        /// Its message.
        message: String,
    },
    /// Every daemon is ready. Whoever reads this starts to read its splits.
    Go,
    /// What the daemon has recorded so far.
    Heartbeat {
        /// Of the daemon alone.
        figures: Figures,
    },
    /// The daemon's part of the run is over. Nothing follows from the daemon.
    Finished {
        /// What it recorded in all, with the status of its part.
        figures: Figures,
    },
}

/// What a daemon needs to plan and run its part of a run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Job {
    /// As in [`Message::Hello`].
    pub(crate) run: String,
    /// Which process of the run this daemon is. The caller is 0, and the daemons follow in the order of its roster.
    pub(crate) process: usize,
    /// The name of every process, in their order: for messages and for the figures.
    pub(crate) names: Vec<String>,
    /// Per daemon the host and the port of its data listener, in the order of the processes from 1 on.
    pub(crate) roster: Vec<(String, u16)>,
    /// The number of the caller's `Tier`, so that every process records as much.
    pub(crate) tier: u8,
    /// How many events the log of the daemon keeps.
    pub(crate) events: usize,
    /// The plan document, as the caller got it.
    pub(crate) document: String,
}

impl Message {
    /// The control that carries this message, without bytes.
    pub(crate) fn control(&self) -> Control {
        // Texts, numbers and lists of them: nothing in a message that JSON cannot hold.
        let text = serde_json::to_string(self).expect("a message is numbers and texts");
        Control { text, bytes: Bytes::new() }
    }

    /// Reads the message of a control that `peer` sent. An error of kind `Internal` if it is none: only another
    /// process of the same engine writes them.
    pub(crate) fn of(control: &Control, peer: &str) -> Result<Message> {
        let unread = |e: serde_json::Error| {
            Error::internal(format!("{peer} sent a control that this version does not read: {e}"))
        };
        serde_json::from_str(&control.text).map_err(unread)
    }

    /// The refusal that tells the caller `error`.
    pub(crate) fn refuse(error: &Error) -> Message {
        Message::Refuse { kind: kind_name(error.kind).to_string(), message: error.message.clone() }
    }

    /// What a message is called where one of another kind was expected.
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Message::Hello { .. } => "hello",
            Message::Welcome { .. } => "welcome",
            Message::Job(_) => "job",
            Message::Peer { .. } => "peer",
            Message::Deal { .. } => "deal",
            Message::Ready => "ready",
            Message::Refuse { .. } => "refuse",
            Message::Go => "go",
            Message::Heartbeat { .. } => "heartbeat",
            Message::Finished { .. } => "finished",
        }
    }
}

/// The error that a [`Message::Refuse`] tells. A kind that this version does not know is `Internal`.
pub(crate) fn refused(kind: &str, message: String) -> Error {
    let kind = match kind {
        "invalid" => ErrorKind::Invalid,
        "unsupported" => ErrorKind::Unsupported,
        "data" => ErrorKind::Data,
        "io" => ErrorKind::Io,
        "memory" => ErrorKind::Memory,
        "cancelled" => ErrorKind::Cancelled,
        "lost" => ErrorKind::Lost,
        _ => ErrorKind::Internal,
    };
    Error { kind, message }
}

fn kind_name(kind: ErrorKind) -> &'static str {
    match kind {
        ErrorKind::Invalid => "invalid",
        ErrorKind::Unsupported => "unsupported",
        ErrorKind::Data => "data",
        ErrorKind::Io => "io",
        ErrorKind::Memory => "memory",
        ErrorKind::Cancelled => "cancelled",
        ErrorKind::Lost => "lost",
        ErrorKind::Internal => "internal",
    }
}

#[cfg(test)]
mod tests {
    use nautilus_runtime::Snapshot;

    use super::*;
    use crate::deal::Part;

    fn job() -> Job {
        Job {
            run: "5f-1c".into(),
            process: 2,
            names: ["local", "worker-0@a", "worker-1@b"].map(String::from).to_vec(),
            roster: vec![("a".into(), 4100), ("b".into(), 4101)],
            tier: 3,
            events: 1024,
            document: r#"{"version": 2, "nodes": []}"#.into(),
        }
    }

    #[test]
    fn every_message_is_read_as_it_was_written() {
        let figures = Figures::of(&Snapshot::default(), "worker-1@b");
        let deal = Deal {
            parts: vec![Part { item: 3, first: 8, count: 4, cost: 1 << 40 }],
            ranges: vec![0..1, 1..1],
            starts: vec![vec![0, 512, 700]],
            groups: vec![12],
            files: None,
        };
        let messages = [
            Message::Hello { version: VERSION.into(), run: "5f-1c".into() },
            Message::Welcome {
                version: VERSION.into(),
                threads: 8,
                memory: 1 << 33,
                cores: 16,
                host: "b".into(),
                port: 4101,
            },
            Message::Job(job()),
            Message::Peer { run: "5f-1c".into(), process: 1, cache: true },
            Message::Deal { deal, versions: vec![("s3://trips/01.parquet".into(), "9b2c".into())] },
            Message::Ready,
            Message::refuse(&Error::memory("the run needs at least 300 MB")),
            Message::Go,
            Message::Heartbeat { figures: figures.clone() },
            Message::Finished { figures },
        ];
        for message in messages {
            let control = message.control();
            assert!(control.bytes.is_empty());
            assert_eq!(Message::of(&control, "worker-1@b").unwrap(), message, "{}", control.text);
        }
    }

    #[test]
    fn a_text_that_is_no_message_names_who_sent_it() {
        let control = Control { text: r#"{"launch": {}}"#.into(), bytes: Bytes::new() };
        let error = Message::of(&control, "10.0.0.7:9000").unwrap_err();
        assert_eq!(error.kind, ErrorKind::Internal);
        assert!(error.message.starts_with("10.0.0.7:9000 sent a control"), "{error}");
    }

    #[test]
    fn a_refusal_keeps_the_kind_of_its_error() {
        let all = [
            ErrorKind::Invalid,
            ErrorKind::Unsupported,
            ErrorKind::Data,
            ErrorKind::Io,
            ErrorKind::Memory,
            ErrorKind::Cancelled,
            ErrorKind::Lost,
            ErrorKind::Internal,
        ];
        for kind in all {
            let Message::Refuse { kind: name, message } = Message::refuse(&Error { kind, message: "why".into() })
            else {
                panic!("a refusal is a refuse");
            };
            let error = refused(&name, message);
            assert_eq!((error.kind, &*error.message), (kind, "why"));
        }
        assert_eq!(refused("a kind of a later version", String::new()).kind, ErrorKind::Internal);
    }
}
