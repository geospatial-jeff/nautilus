//! What the tests of this crate share: connections over the loopback interface of this machine, a proxy that can
//! cut one, silence it and slow it down, and an operator made of two functions.

#![allow(dead_code)] // each test file compiles this module for itself

use std::io::{Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use bytes::Bytes;
use nautilus_core::{Operator, Out, Payload, Rank, Result};
use nautilus_net::{Connection, Control, Listener, Net, Security};

/// Longer than anything here takes, so that a test which waits for what never comes fails and does not hang.
pub const PATIENCE: Duration = Duration::from_secs(10);

pub const SECRET: &[u8] = b"the-secret-of-the-tests-0123456789";

pub fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The threads of one process, without TLS.
pub fn net(secret: Option<&[u8]>) -> Net {
    Net::new(Security { secret: secret.map(<[u8]>::to_vec), tls: None }).expect("a net")
}

/// A control without an attachment.
pub fn text(text: &str) -> Control {
    Control { text: text.to_string(), bytes: Bytes::new() }
}

/// A connection from `dialer` to `listener`, as the side that dialed has it and as the side that accepted has it.
pub fn pair(dialer: &Net, listener: &Listener) -> (Connection, Connection) {
    pair_through(dialer, listener, listener.port())
}

/// As [`pair`], dialing `port`, behind which something passes the bytes on to the listener. The side that dials
/// says something first: a listener returns a connection only then.
pub fn pair_through(dialer: &Net, listener: &Listener, port: u16) -> (Connection, Connection) {
    let dialed = dialer.dial("127.0.0.1", port, PATIENCE).expect("a connection");
    dialed.send(&text("first")).expect("the first control is written");
    let accepted = listener.accept(PATIENCE).expect("the listener works").expect("the connection is accepted");
    assert_eq!(accepted.receive(PATIENCE).expect("the connection is open"), Some(text("first")));
    (dialed, accepted)
}

/// Waits until `is_so` holds, and fails the test if it does not within [`PATIENCE`].
pub fn wait_until(what: &str, mut is_so: impl FnMut() -> bool) {
    let start = Instant::now();
    while !is_so() {
        assert!(start.elapsed() < PATIENCE, "waited in vain until {what}");
        thread::sleep(Duration::from_millis(2));
    }
}

/// Bytes that a [`Proxy`] passes on at a time.
const PIECE: usize = 1 << 14;

/// Passes the bytes of one connection on to a port of this machine and back, until it is cut or silenced.
pub struct Proxy {
    pub port: u16,
    /// Its side of both halves of the connection, once somebody has connected.
    sockets: Arc<Mutex<Vec<TcpStream>>>,
    /// What arrives is taken and not passed on.
    is_silent: Arc<AtomicBool>,
    /// Milliseconds that it waits after each piece that it has passed on.
    pause: Arc<AtomicU64>,
}

/// Passes on what arrives on `from`, a piece at a time, until that direction ends.
fn pass_on(mut from: TcpStream, mut to: TcpStream, is_silent: &AtomicBool, pause: &AtomicU64) {
    let mut piece = [0u8; PIECE];
    loop {
        let read = match from.read(&mut piece) {
            Ok(0) | Err(_) => break,
            Ok(read) => read,
        };
        if is_silent.load(SeqCst) {
            continue;
        }
        if to.write_all(&piece[..read]).is_err() {
            break;
        }
        thread::sleep(Duration::from_millis(pause.load(SeqCst)));
    }
    // The end of one direction is passed on, as a connection without a proxy would end. A proxy that is silent
    // keeps the end to itself too.
    if !is_silent.load(SeqCst) {
        let _ = to.shutdown(Shutdown::Write);
    }
}

impl Proxy {
    /// A proxy for the first connection to its port, which it passes on to `target`.
    pub fn to(target: u16) -> Proxy {
        let listener = TcpListener::bind("127.0.0.1:0").expect("a port for the proxy");
        let port = listener.local_addr().expect("the address of the proxy").port();
        let sockets = Arc::new(Mutex::new(vec![]));
        let (is_silent, pause) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicU64::new(0)));
        let (kept, silent, wait) = (sockets.clone(), is_silent.clone(), pause.clone());
        thread::spawn(move || {
            let Ok((near, _)) = listener.accept() else { return };
            let Ok(far) = TcpStream::connect(("127.0.0.1", target)) else { return };
            for (from, to) in [(&near, &far), (&far, &near)] {
                let (Ok(from), Ok(to)) = (from.try_clone(), to.try_clone()) else { return };
                let (silent, wait) = (silent.clone(), wait.clone());
                thread::spawn(move || pass_on(from, to, &silent, &wait));
            }
            lock(&kept).extend([near, far]);
        });
        Proxy { port, sockets, is_silent, pause }
    }

    /// Closes both halves at once, in both directions, as a network that fails does.
    pub fn cut(&self) {
        wait_until("the proxy has its connection", || lock(&self.sockets).len() == 2);
        for socket in lock(&self.sockets).iter() {
            let _ = socket.shutdown(Shutdown::Both);
        }
    }

    /// From now on takes what arrives and passes nothing on, not even the end of a direction: both sides stay
    /// connected and hear nothing, as from a machine that is lost.
    pub fn silence(&self) {
        self.is_silent.store(true, SeqCst);
    }

    /// From now on waits `pause` after each piece that it has passed on, which is 16 KiB at most.
    pub fn slow(&self, pause: Duration) {
        self.pause.store(pause.as_millis() as u64, SeqCst);
    }
}

/// An operator made of two functions.
struct Calls<D, A>(D, A);

impl<D, A> Operator for Calls<D, A>
where
    D: FnMut(Payload, &dyn Out) -> Result<()> + Send,
    A: FnMut(Rank, &dyn Out) -> Result<()> + Send,
{
    fn on_data(&mut self, _: usize, payload: Payload, out: &dyn Out) -> Result<()> {
        self.0(payload, out)
    }
    fn on_advance(&mut self, mark: Rank, out: &dyn Out) -> Result<()> {
        self.1(mark, out)
    }
}

/// See [`Calls`].
pub fn operator(
    on_data: impl FnMut(Payload, &dyn Out) -> Result<()> + Send + 'static,
    on_advance: impl FnMut(Rank, &dyn Out) -> Result<()> + Send + 'static,
) -> Box<dyn Operator> {
    Box::new(Calls(on_data, on_advance))
}
