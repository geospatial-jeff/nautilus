//! Listening, dialing and the controls that cross before a run: a listener returns only peers of the engine, every
//! wait ends, and what was sent arrives in its order.

mod common;

use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant};

use common::{PATIENCE, SECRET, net, pair, text, wait_until};
use nautilus_core::ErrorKind;
use nautilus_net::{Control, Security, is_loopback, must_have_secret};

const SHORT: Duration = Duration::from_millis(50);

#[test]
fn a_peer_that_connects_and_closes_is_counted_and_never_returned() {
    // Without a secret, as a daemon of one machine runs: nothing but the first frame tells a peer from a probe.
    let listening = net(None);
    let listener = listening.listen("127.0.0.1", 0).expect("a listener");
    let address = ("127.0.0.1", listener.port());

    // What a health check does.
    drop(TcpStream::connect(address).expect("the port is open"));
    wait_until("the probe is counted", || listener.rejected() == 1);

    // Bytes that are no frame.
    let mut stranger = TcpStream::connect(address).expect("the port is open");
    stranger.write_all(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n").expect("the request is written");
    wait_until("the stranger is counted", || listener.rejected() == 2);

    assert!(listener.accept(SHORT).expect("the listener works").is_none());
    let dialing = net(None);
    let (dialed, accepted) = pair(&dialing, &listener);
    accepted.send(&text("welcome")).expect("the answer is written");
    assert_eq!(dialed.receive(PATIENCE).expect("the connection is open"), Some(text("welcome")));
    assert_eq!(listener.rejected(), 2);
}

#[test]
fn a_port_that_is_taken_cannot_be_listened_on() {
    let taken = TcpListener::bind("127.0.0.1:0").expect("a port");
    let port = taken.local_addr().expect("its address").port();
    let error = net(None).listen("127.0.0.1", port).err().expect("a refusal");
    assert_eq!(error.kind, ErrorKind::Io, "{error}");
    assert!(error.message.starts_with(&format!("cannot listen on 127.0.0.1:{port}: ")), "{error}");
}

#[test]
fn dialing_where_nobody_listens_gives_up_when_the_patience_is_over() {
    // A port that was free a moment ago.
    let port = TcpListener::bind("127.0.0.1:0").expect("a port").local_addr().expect("its address").port();
    let start = Instant::now();
    let error = net(None).dial("127.0.0.1", port, Duration::from_secs(1)).err().expect("nobody listens");
    assert_eq!(error.kind, ErrorKind::Io, "{error}");
    assert!(error.message.starts_with(&format!("daemon at 127.0.0.1:{port} never accepted within 1s: ")), "{error}");
    assert!(start.elapsed() >= Duration::from_secs(1), "gave up after {:?}", start.elapsed());
    assert!(start.elapsed() < Duration::from_secs(5), "gave up only after {:?}", start.elapsed());
}

#[test]
fn a_listener_that_starts_late_is_reached_within_the_patience() {
    let port = TcpListener::bind("127.0.0.1:0").expect("a port").local_addr().expect("its address").port();
    let late = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(500));
        let listening = net(Some(SECRET));
        let listener = listening.listen("127.0.0.1", port).expect("the port is still free");
        let accepted = listener.accept(PATIENCE).expect("the listener works").expect("a connection");
        accepted.receive(PATIENCE).expect("the connection is open")
    });
    let dialing = net(Some(SECRET));
    let dialed = dialing.dial("127.0.0.1", port, PATIENCE).expect("the listener was reached");
    dialed.send(&text("at last")).expect("the control is written");
    assert_eq!(late.join().expect("the listening thread ended well"), Some(text("at last")));
}

#[test]
fn receive_returns_nothing_while_nothing_arrives_and_an_error_once_the_peer_is_gone() {
    let (listening, dialing) = (net(Some(SECRET)), net(Some(SECRET)));
    let listener = listening.listen("127.0.0.1", 0).expect("a listener");
    let (dialed, accepted) = pair(&dialing, &listener);
    assert_eq!(accepted.receive(SHORT).expect("the connection is open"), None);
    assert_eq!(accepted.receive(Duration::ZERO).expect("the connection is open"), None);

    // What was said before the end is still heard.
    dialed.send(&text("last words")).expect("the control is written");
    drop(dialed);
    assert_eq!(accepted.receive(PATIENCE).expect("the control came before the end"), Some(text("last words")));
    let error = accepted.receive(PATIENCE).expect_err("the peer is gone");
    assert_eq!(error.kind, ErrorKind::Lost, "{error}");
    assert_eq!(error.message, format!("{} closed the connection", accepted.peer()));
    let error = accepted.send(&text("anybody?")).expect_err("the peer is gone");
    assert_eq!(error.kind, ErrorKind::Lost, "{error}");
}

#[test]
fn a_connection_ends_with_the_threads_that_serve_it() {
    let (listening, dialing) = (net(None), net(None));
    let listener = listening.listen("127.0.0.1", 0).expect("a listener");
    let (dialed, accepted) = pair(&dialing, &listener);
    drop(dialing);
    assert_eq!(accepted.receive(PATIENCE).expect_err("the other side has ended").kind, ErrorKind::Lost);
    assert_eq!(dialed.receive(PATIENCE).expect_err("its threads have ended").kind, ErrorKind::Lost);
    drop(listening);
    assert!(listener.accept(PATIENCE).is_err(), "a listener without threads still waits");
}

#[test]
fn controls_arrive_whole_and_in_the_order_in_which_they_were_sent() {
    let (listening, dialing) = (net(Some(SECRET)), net(Some(SECRET)));
    let listener = listening.listen("127.0.0.1", 0).expect("a listener");
    let (dialed, accepted) = pair(&dialing, &listener);
    // Attachments of no byte, of a few, and of more than the task that reads asks the system for at a time.
    let sizes = [0, 1, 7, 70_000, 3 << 20, 0, 12];
    let control = |number: usize, size: usize| Control {
        text: format!("{{\"number\": {number}, \"what\": \"größe\"}}"),
        bytes: (0..size).map(|at| (at * 31 + number) as u8).collect(),
    };
    let sender = std::thread::spawn(move || {
        for (number, size) in sizes.into_iter().enumerate() {
            dialed.send(&control(number, size)).expect("the control is written");
        }
        dialed
    });
    for (number, size) in sizes.into_iter().enumerate() {
        let got = accepted.receive(PATIENCE).expect("the connection is open").expect("a control");
        // Not `assert_eq`, which would print megabytes.
        assert!(got == control(number, size), "control {number} came as {:?} with {} bytes", got.text, got.bytes.len());
    }
    // The other direction, while the first is idle.
    let dialed = sender.join().expect("the sending thread ended well");
    accepted.send(&control(99, 1000)).expect("the answer is written");
    assert_eq!(dialed.receive(PATIENCE).expect("the connection is open"), Some(control(99, 1000)));
}

#[test]
fn only_this_machine_may_be_listened_on_without_a_secret() {
    for host in ["127.0.0.1", "127.8.9.10", "::1", "localhost"] {
        assert!(is_loopback(host), "{host}");
        assert!(must_have_secret(host, &Security::default()).is_ok(), "{host}");
    }
    let with_secret = Security { secret: Some(SECRET.to_vec()), tls: None };
    for host in ["", "0.0.0.0", "::", "192.0.2.7", "2001:db8::1"] {
        assert!(!is_loopback(host), "{host}");
        assert!(must_have_secret(host, &with_secret).is_ok(), "{host}");
    }
    let error = must_have_secret("0.0.0.0", &Security::default()).expect_err("all interfaces without a secret");
    assert_eq!(error.kind, ErrorKind::Invalid);
    // The text of `require_secret_for_bind` on `main`.
    assert_eq!(
        error.message,
        "refusing to bind '0.0.0.0' (a non-loopback interface) without a cluster secret: set \
         NAUTILUS_CLUSTER_SECRET (the same value on every node) — e.g. `export \
         NAUTILUS_CLUSTER_SECRET=$(openssl rand -hex 32)` — or bind 127.0.0.1 for a local-only run"
    );
}
