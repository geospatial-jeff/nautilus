//! What the processes of a run say to each other outside the data path: the controls of its start and of its end.
//!
//! Each is one [`Message`], sent as JSON in the text of a [`Control`]. Only the constants of a [`Job`] are not JSON:
//! they travel beside it, in the bytes of the same control. On the connection between the calling process and one
//! daemon the messages follow each other in this order:
//!
//! | Who | Says | When |
//! |---|---|---|
//! | caller | [`Message::Hello`] | it has dialed |
//! | daemon | [`Message::Welcome`], or `Refuse` | at once |
//! | caller | [`Message::Job`] | it has planned and dealt the splits |
//! | daemon | [`Message::Ready`], or `Refuse` | it has planned the same, and is connected to every other daemon |
//! | caller | [`Message::Go`] | every daemon is ready |
//! | daemon | [`Message::Heartbeat`], repeated | its part of the run is under way |
//! | daemon | [`Message::Finished`] | its part of the run is over, well or not |
//!
//! Between two daemons there is one message, [`Message::Peer`], the first on the connection. That a run fails
//! (`nautilus_runtime::Peers::failed`), and that its outputs are complete (`nautilus_net::Links::end`), is said on
//! the data path, because both must keep their place among the payloads.
//!
//! What must not be broken here: **`Hello`, `Welcome` and `Refuse` keep their form in every version of the engine.**
//! They are what two different versions say to each other before one refuses the other, and a message that the other
//! cannot read would hide which versions they are.

use nautilus_core::{Error, ErrorKind, Result};
use nautilus_net::Control;
use serde::{Deserialize, Serialize};

use crate::figures::Figures;

/// The version of this engine. All processes of a run must have the same, because they must plan the same.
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
    /// The first control on a connection between two daemons: who dialed, and for which run.
    Peer {
        /// As in [`Message::Hello`].
        run: String,
        /// The process that dialed, counted as in [`Job::process`].
        process: usize,
    },
    /// The daemon can run its part: it has the same splits, enough memory and a connection to every other daemon.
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
    /// `Leader::number` of the leader by which the caller has ordered the splits.
    pub(crate) leader: Option<usize>,
    /// Per process the first rank of its splits and the rank after its last, in the caller's order.
    pub(crate) deal: Vec<(u64, u64)>,
    /// `deal::digest` of the caller's plan, in hexadecimal digits.
    pub(crate) digest: String,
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
        Control { text, bytes: vec![] }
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
    let kind = KINDS.iter().find(|(_, name)| *name == kind).map_or(ErrorKind::Internal, |(kind, _)| *kind);
    Error { kind, message }
}

/// The names under which the kinds of an error cross. A kind keeps its name in every version.
const KINDS: [(ErrorKind, &str); 8] = [
    (ErrorKind::Invalid, "invalid"),
    (ErrorKind::Unsupported, "unsupported"),
    (ErrorKind::Data, "data"),
    (ErrorKind::Io, "io"),
    (ErrorKind::Memory, "memory"),
    (ErrorKind::Cancelled, "cancelled"),
    (ErrorKind::Lost, "lost"),
    (ErrorKind::Internal, "internal"),
];

fn kind_name(kind: ErrorKind) -> &'static str {
    KINDS.iter().find(|(known, _)| *known == kind).map_or("internal", |(_, name)| name)
}

/// Bytes as hexadecimal digits, for [`Job::digest`].
pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use nautilus_runtime::Snapshot;

    use super::*;

    fn job() -> Job {
        Job {
            run: "5f-1c".into(),
            process: 2,
            names: ["local", "worker-0@a", "worker-1@b"].map(String::from).to_vec(),
            leader: Some(1),
            deal: vec![(0, 4), (4, 4), (4, 9)],
            digest: hex(&[0, 255, 16]),
            roster: vec![("a".into(), 4100), ("b".into(), 4101)],
            tier: 3,
            events: 1024,
            document: r#"{"version": 1, "nodes": []}"#.into(),
        }
    }

    #[test]
    fn every_message_is_read_as_it_was_written() {
        let figures = Figures::of(&Snapshot::default(), "worker-1@b");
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
            Message::Peer { run: "5f-1c".into(), process: 1 },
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
        let control = Control { text: r#"{"launch": {}}"#.into(), bytes: vec![] };
        let error = Message::of(&control, "10.0.0.7:9000").unwrap_err();
        assert_eq!(error.kind, ErrorKind::Internal);
        assert!(error.message.starts_with("10.0.0.7:9000 sent a control"), "{error}");
    }

    #[test]
    fn a_refusal_keeps_the_kind_of_its_error() {
        for (kind, _) in KINDS {
            let Message::Refuse { kind: name, message } = Message::refuse(&Error { kind, message: "why".into() })
            else {
                panic!("a refusal is a refuse");
            };
            let error = refused(&name, message);
            assert_eq!((error.kind, &*error.message), (kind, "why"));
        }
        assert_eq!(refused("a kind of a later version", String::new()).kind, ErrorKind::Internal);
    }

    #[test]
    fn a_digest_is_two_digits_a_byte() {
        assert_eq!(hex(&[0, 255, 16]), "00ff10");
    }
}
