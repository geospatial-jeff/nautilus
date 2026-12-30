//! The handshake with the cluster secret: the proof is that of the Python engine on the branch `main`, and a
//! listener with a secret takes only a peer that holds the same one.

mod common;

use std::time::Duration;

use common::{PATIENCE, SECRET, net, pair, text, wait_until};
use nautilus_core::ErrorKind;
use nautilus_net::auth::proof;
use nautilus_net::{Net, Security};

fn from_hex(hex: &str) -> Vec<u8> {
    assert!(hex.len().is_multiple_of(2), "{hex} has half a byte");
    (0..hex.len()).step_by(2).map(|at| u8::from_str_radix(&hex[at..at + 2], 16).expect("hex digits")).collect()
}

fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[test]
fn the_proof_is_the_one_that_the_python_engine_computes() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../conformance/vectors.json");
    let vectors = std::fs::read_to_string(path).unwrap_or_else(|error| panic!("{path}: {error}"));
    let vectors: serde_json::Value = serde_json::from_str(&vectors).expect("the vectors are JSON");
    let part = |name: &str| from_hex(vectors["auth_proof"][name].as_str().unwrap_or_else(|| panic!("no {name}")));
    let computed = proof(&part("secret_hex"), &part("server_nonce_hex"), &part("client_nonce_hex"), &part("tag_hex"));
    assert_eq!(computed.to_vec(), part("proof_hex"));

    // The value that `tests/port/test_security.py` of `main` holds.
    let computed = proof(b"a-sufficiently-long-test-secret-0123456789", &[1; 32], &[2; 32], b"C");
    assert_eq!(to_hex(&computed), "cb9c70427e5d4c21d05494fb4d0461c88f4ecff1379f636b7f22db1dd156d83a");
}

#[test]
fn two_sides_with_the_same_secret_talk_in_both_directions() {
    let (listening, dialing) = (net(Some(SECRET)), net(Some(SECRET)));
    let listener = listening.listen("127.0.0.1", 0).expect("a listener");
    let (dialed, accepted) = pair(&dialing, &listener);
    assert_eq!(dialed.peer(), format!("127.0.0.1:{}", listener.port()));
    assert!(accepted.peer().starts_with("127.0.0.1:"), "{}", accepted.peer());
    accepted.send(&text("welcome")).expect("the answer is written");
    assert_eq!(dialed.receive(PATIENCE).expect("the connection is open"), Some(text("welcome")));
    assert_eq!(listener.rejected(), 0);
}

#[test]
fn a_peer_with_another_secret_is_refused_and_both_sides_know() {
    let (listening, dialing) = (net(Some(SECRET)), net(Some(b"another-secret-0123456789")));
    let listener = listening.listen("127.0.0.1", 0).expect("a listener");
    let error = dialing.dial("127.0.0.1", listener.port(), PATIENCE).err().expect("a refusal");
    assert_eq!(error.kind, ErrorKind::Invalid, "{error}");
    // What the caller of the Python engine is told: the listener closes without a word.
    assert_eq!(error.message, format!("127.0.0.1:{}: peer closed during the handshake", listener.port()));
    wait_until("the listener has counted the peer", || listener.rejected() == 1);
    assert!(listener.accept(Duration::from_millis(50)).expect("the listener works").is_none());
    // The listener goes on to take those that hold its secret.
    let again = net(Some(SECRET));
    pair(&again, &listener);
}

#[test]
fn a_peer_without_a_secret_is_refused_and_told_why() {
    let (listening, dialing) = (net(Some(SECRET)), net(None));
    let listener = listening.listen("127.0.0.1", 0).expect("a listener");
    // The side without a secret makes no handshake, so it has a connection until it reads what the listener says.
    let dialed = dialing.dial("127.0.0.1", listener.port(), PATIENCE).expect("a connection");
    // Shorter than the answer that the listener waits for, so that the listener is still there to be read.
    let answer = dialed.send(&text("hi")).and_then(|()| dialed.receive(PATIENCE));
    let error = answer.expect_err("a peer without a secret was answered");
    assert_eq!(error.kind, ErrorKind::Invalid, "{error}");
    assert!(error.message.contains("NAUTILUS_CLUSTER_SECRET"), "{error}");
    drop(dialed);
    wait_until("the listener has counted the peer", || listener.rejected() == 1);
    assert!(listener.accept(Duration::from_millis(50)).expect("the listener works").is_none());
}

#[test]
fn a_secret_of_fewer_than_16_bytes_is_refused() {
    let error = Net::new(Security { secret: Some(vec![7; 15]), tls: None }).err().expect("a refusal");
    assert_eq!(error.kind, ErrorKind::Invalid);
    assert_eq!(error.message, "cluster secret is 15 bytes; use at least 16 (e.g. `openssl rand -hex 32`)");
    assert!(Net::new(Security { secret: Some(vec![7; 16]), tls: None }).is_ok());
}
