//! Silence on a connection: a side that waits for a byte longer than the silence of its `Net` ends the connection as
//! broken, and the frames that a side writes when it has nothing to say keep a quiet connection.
//!
//! The engine runs with 5 seconds until such a frame and 30 seconds of silence. The `Net`s here have shorter times,
//! so that a test waits two seconds where a run would wait half a minute.

mod common;

use std::time::{Duration, Instant};

use common::{PATIENCE, Proxy, SECRET, pair, pair_through, text};
use nautilus_core::ErrorKind;
use nautilus_net::{Control, Net};

/// How long a side has nothing to write before it writes a frame that carries nothing.
const IDLE: Duration = Duration::from_millis(50);
/// How long a side waits for a byte before it ends its connection.
const SILENCE: Duration = Duration::from_secs(2);

fn net() -> Net {
    common::net(Some(SECRET)).with_times(IDLE, SILENCE)
}

#[test]
fn a_peer_that_stays_connected_and_goes_silent_ends_the_connection_within_the_silence() {
    let (listening, dialing) = (net(), net());
    let listener = listening.listen("127.0.0.1", 0).expect("a listener");
    let proxy = Proxy::to(listener.port());
    let (dialed, accepted) = pair_through(&dialing, &listener, proxy.port);

    // Both sides stay connected to the proxy, and neither is told that the other has gone.
    proxy.silence();
    let start = Instant::now();
    for side in [&dialed, &accepted] {
        let error = side.receive(PATIENCE).expect_err("a side that hears nothing still waits");
        assert_eq!(error.kind, ErrorKind::Lost, "{error}");
        assert_eq!(error.message, format!("the connection to {} broke: no byte arrived for 2s", side.peer()));
    }
    assert!(start.elapsed() < 3 * SILENCE, "the silence was found only after {:?}", start.elapsed());
}

#[test]
fn a_connection_on_which_nothing_is_said_is_kept_while_both_sides_are_there() {
    let (listening, dialing) = (net(), net());
    let listener = listening.listen("127.0.0.1", 0).expect("a listener");
    let (dialed, accepted) = pair(&dialing, &listener);

    assert_eq!(dialed.receive(3 * SILENCE).expect("a quiet connection was ended"), None);
    assert_eq!(accepted.receive(Duration::ZERO).expect("a quiet connection was ended"), None);
    accepted.send(&text("still there?")).expect("the control is written");
    assert_eq!(dialed.receive(PATIENCE).expect("the connection is open"), Some(text("still there?")));
    dialed.send(&text("yes")).expect("the control is written");
    assert_eq!(accepted.receive(PATIENCE).expect("the connection is open"), Some(text("yes")));
}

#[test]
fn a_side_that_writes_no_frame_while_it_has_nothing_to_say_is_taken_for_gone() {
    // What keeps the quiet connection of the test above: here the side that dials writes no frame of its own for
    // an hour, and the other side, which is there and hears nothing, gives it up.
    let quiet = common::net(Some(SECRET)).with_times(Duration::from_secs(3600), SILENCE);
    let listening = net();
    let listener = listening.listen("127.0.0.1", 0).expect("a listener");
    let (_dialed, accepted) = pair(&quiet, &listener);

    let error = accepted.receive(PATIENCE).expect_err("a side that hears nothing still waits");
    assert_eq!(error.kind, ErrorKind::Lost, "{error}");
    assert_eq!(error.message, format!("the connection to {} broke: no byte arrived for 2s", accepted.peer()));
}

#[test]
fn a_control_that_takes_longer_than_the_silence_to_arrive_arrives_whole() {
    let (listening, dialing) = (net(), net());
    let listener = listening.listen("127.0.0.1", 0).expect("a listener");
    let proxy = Proxy::to(listener.port());
    let (dialed, accepted) = pair_through(&dialing, &listener, proxy.port);

    // 128 pieces of the proxy, each 25 ms after the last: bytes keep arriving for more than three seconds.
    proxy.slow(Duration::from_millis(25));
    let large = Control { text: "large".to_string(), bytes: (0..2 << 20).map(|at| (at / 3) as u8).collect() };
    let start = Instant::now();
    dialed.send(&large).expect("the control is written");
    let got = accepted.receive(3 * PATIENCE).expect("a body that kept arriving was given up").expect("a control");
    // Not `assert_eq`, which would print megabytes.
    assert!(got == large, "the control arrived as {:?} with {} bytes", got.text, got.bytes.len());
    assert!(start.elapsed() > SILENCE, "the control took {:?}, no longer than the silence", start.elapsed());
}

#[test]
fn a_side_that_dialed_and_says_nothing_is_returned_by_the_listener_and_has_no_control() {
    let (listening, dialing) = (net(), net());
    let listener = listening.listen("127.0.0.1", 0).expect("a listener");
    let dialed = dialing.dial("127.0.0.1", listener.port(), PATIENCE).expect("a connection");

    // Its first frame is the one that it writes because it has nothing to say.
    let accepted = listener.accept(PATIENCE).expect("the listener works").expect("the connection is accepted");
    assert_eq!(accepted.receive(Duration::ZERO).expect("the connection is open"), None);
    dialed.send(&text("now")).expect("the control is written");
    assert_eq!(accepted.receive(PATIENCE).expect("the connection is open"), Some(text("now")));
    assert_eq!(listener.rejected(), 0);
}
