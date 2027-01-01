//! The one error type of the engine.

use std::fmt;

/// `std::result::Result` with [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

/// Whose fault an error is. The binding turns each kind into the Python exception named beside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// The computation is wrong as written: a name, a type, a dimension (`ValueError`).
    Invalid,
    /// The engine has no way to run this yet (`NotImplementedError`).
    Unsupported,
    /// The input is not what its format promises (`ValueError`).
    Data,
    /// A file or a server failed (`OSError`).
    Io,
    /// The plan needs more than the memory limit (`MemoryError`).
    Memory,
    /// The caller asked the run to stop.
    Cancelled,
    /// Another process of the run is gone or cannot be reached any more (`WorkerCrashed`). An error that such a
    /// process reports itself keeps its own kind.
    Lost,
    /// A fault of the engine, a panic included (`RuntimeError`).
    Internal,
}

impl ErrorKind {
    /// The name of the Python exception, for the record of a run.
    pub fn exc_type(self) -> &'static str {
        match self {
            ErrorKind::Invalid | ErrorKind::Data => "ValueError",
            ErrorKind::Unsupported => "NotImplementedError",
            ErrorKind::Io => "OSError",
            ErrorKind::Memory => "MemoryError",
            ErrorKind::Cancelled | ErrorKind::Internal => "RuntimeError",
            ErrorKind::Lost => "WorkerCrashed",
        }
    }
}

/// An error with a text that names what the user can act on: the file, the column, the sizes.
#[derive(Clone, Debug)]
pub struct Error {
    /// Decides the exception in Python.
    pub kind: ErrorKind,
    /// Complete sentences are not needed; names and numbers are.
    pub message: String,
}

macro_rules! constructors {
    ($($(#[$doc:meta])* $name:ident $kind:ident;)*) => {
        impl Error {
            $($(#[$doc])* pub fn $name(message: impl Into<String>) -> Self {
                Error { kind: ErrorKind::$kind, message: message.into() }
            })*
        }
    };
}
constructors! {
    /// See [`ErrorKind::Invalid`].
    invalid Invalid;
    /// See [`ErrorKind::Unsupported`].
    unsupported Unsupported;
    /// See [`ErrorKind::Data`].
    data Data;
    /// See [`ErrorKind::Io`].
    io Io;
    /// See [`ErrorKind::Memory`].
    memory Memory;
    /// See [`ErrorKind::Cancelled`].
    cancelled Cancelled;
    /// See [`ErrorKind::Lost`].
    lost Lost;
    /// See [`ErrorKind::Internal`].
    internal Internal;
}

impl Error {
    /// The same error with `place` in front, for a layer that knows the file or the operator.
    pub fn at(mut self, place: impl fmt::Display) -> Self {
        self.message = format!("{place}: {}", self.message);
        self
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}
impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Error::io(error.to_string())
    }
}
impl From<arrow::error::ArrowError> for Error {
    fn from(error: arrow::error::ArrowError) -> Self {
        use arrow::error::ArrowError::*;
        match error {
            IoError(msg, _) => Error::io(msg),
            MemoryError(msg) => Error::memory(msg),
            InvalidArgumentError(msg) | SchemaError(msg) | ParseError(msg) | CastError(msg) | ComputeError(msg) => {
                Error::data(msg)
            }
            NotYetImplemented(msg) => Error::unsupported(msg),
            other => Error::internal(other.to_string()),
        }
    }
}
