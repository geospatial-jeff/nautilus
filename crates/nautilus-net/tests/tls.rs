//! Connections under TLS: both sides present a certificate, and each takes only a peer whose certificate the CA of
//! its cluster has signed.
//!
//! The certificates are made with the `openssl` command in a folder that goes with the test. On a machine without
//! such a command, the tests that need certificates say so and check nothing.

mod common;

use std::path::Path;
use std::process::Command;

use common::{PATIENCE, SECRET, pair, text, wait_until};
use nautilus_core::ErrorKind;
use nautilus_net::{Control, Links, LinksConfig, Net, Security, TlsFiles};
use tempfile::TempDir;

/// A CA that signs for two days.
const CA: &str = "\
[req]
distinguished_name = name
x509_extensions = ca
prompt = no
[name]
CN = nautilus test CA
[ca]
basicConstraints = critical,CA:TRUE
keyUsage = critical,keyCertSign,cRLSign
subjectKeyIdentifier = hash
";

/// A node. The names are those under which the tests reach it, though no side compares them with anything.
const NODE: &str = "\
[req]
distinguished_name = name
prompt = no
[name]
CN = nautilus test node
[node]
basicConstraints = CA:FALSE
subjectAltName = DNS:localhost,IP:127.0.0.1
";

fn openssl(folder: &Path, arguments: &str) -> bool {
    let ran = Command::new("openssl").args(arguments.split_whitespace()).current_dir(folder).output();
    ran.is_ok_and(|output| output.status.success())
}

/// Makes a CA in `folder` and a certificate that it has signed. `None` if this machine cannot.
fn cluster(folder: &Path) -> Option<TlsFiles> {
    std::fs::write(folder.join("ca.cnf"), CA).ok()?;
    std::fs::write(folder.join("node.cnf"), NODE).ok()?;
    let key = "-newkey rsa:2048 -nodes -sha256";
    let steps = [
        format!("req -x509 {key} -days 2 -config ca.cnf -keyout ca.key -out ca.crt"),
        format!("req -new {key} -config node.cnf -keyout node.key -out node.csr"),
        "x509 -req -in node.csr -CA ca.crt -CAkey ca.key -CAcreateserial -sha256 -days 2 -extfile node.cnf \
         -extensions node -out node.crt"
            .to_string(),
    ];
    if !steps.iter().all(|step| openssl(folder, step)) {
        eprintln!("skipped: this machine has no `openssl` command that makes certificates");
        return None;
    }
    Some(TlsFiles { cert: folder.join("node.crt"), key: folder.join("node.key"), ca: folder.join("ca.crt") })
}

fn net(secret: Option<&[u8]>, files: &TlsFiles) -> Net {
    Net::new(Security { secret: secret.map(<[u8]>::to_vec), tls: Some(files.clone()) }).expect("a net with TLS")
}

#[test]
fn two_sides_with_certificates_of_one_ca_talk() {
    let folder = TempDir::new().expect("a folder");
    let Some(files) = cluster(folder.path()) else { return };
    // With the handshake of the secret inside TLS, and with TLS alone.
    for secret in [Some(SECRET), None] {
        let (listening, dialing) = (net(secret, &files), net(secret, &files));
        let listener = listening.listen("127.0.0.1", 0).expect("a listener");
        let (dialed, accepted) = pair(&dialing, &listener);
        // More than one record of TLS holds.
        let large = Control { text: "large".to_string(), bytes: (0..300_000).map(|at| (at / 7) as u8).collect() };
        accepted.send(&large).expect("the control is written");
        let got = dialed.receive(PATIENCE).expect("the connection is open").expect("a control");
        assert!(got == large, "the control arrived as {:?} with {} bytes", got.text, got.bytes.len());
        dialed.send(&text("thanks")).expect("the control is written");
        assert_eq!(accepted.receive(PATIENCE).expect("the connection is open"), Some(text("thanks")));
        assert_eq!(listener.rejected(), 0);
    }
}

#[test]
fn a_connection_that_is_dropped_is_told_from_one_that_is_closed() {
    let folder = TempDir::new().expect("a folder");
    let Some(files) = cluster(folder.path()) else { return };
    let (listening, dialing) = (net(Some(SECRET), &files), net(Some(SECRET), &files));
    let listener = listening.listen("127.0.0.1", 0).expect("a listener");

    // Dropped: the connection ends without the closing message of TLS, as that of a process that is killed does.
    let (dialed, accepted) = pair(&dialing, &listener);
    drop(dialed);
    let error = accepted.receive(PATIENCE).expect_err("the peer is gone");
    assert_eq!(error.kind, ErrorKind::Lost, "{error}");
    let unsaid = "broke: it was closed without the closing message of TLS";
    assert_eq!(error.message, format!("the connection to {} {unsaid}", accepted.peer()));

    // Closed by the links of a run, which say first that nothing follows.
    let (dialed, accepted) = pair(&dialing, &listener);
    let config = LinksConfig {
        process: 0,
        names: vec!["local".to_string(), "worker-0@127.0.0.1".to_string()],
        connections: vec![None, Some(dialed)],
        room: 1 << 20,
        recorder: None,
        on_control: Box::new(|_, _| {}),
    };
    Links::start(&dialing, config).shutdown(PATIENCE);
    let error = accepted.receive(PATIENCE).expect_err("the peer has closed");
    assert_eq!(error.kind, ErrorKind::Lost, "{error}");
    assert_eq!(error.message, format!("{} closed the connection", accepted.peer()));
}

#[test]
fn a_peer_that_does_not_speak_tls_is_not_let_in() {
    let folder = TempDir::new().expect("a folder");
    let Some(files) = cluster(folder.path()) else { return };
    let (listening, dialing) = (net(None, &files), common::net(None));
    let listener = listening.listen("127.0.0.1", 0).expect("a listener");
    // The side without TLS has a connection as soon as the listener's machine has taken it.
    let dialed = dialing.dial("127.0.0.1", listener.port(), PATIENCE).expect("a connection");
    let answer = dialed.send(&text("hi")).and_then(|()| dialed.receive(PATIENCE));
    assert!(answer.is_err(), "a peer without TLS was answered: {answer:?}");
    wait_until("the listener has counted the peer", || listener.rejected() == 1);
}

#[test]
fn a_peer_with_a_certificate_of_another_ca_is_refused() {
    let (ours, theirs) = (TempDir::new().expect("a folder"), TempDir::new().expect("a folder"));
    let (Some(ours), Some(theirs)) = (cluster(ours.path()), cluster(theirs.path())) else { return };
    let (listening, dialing) = (net(Some(SECRET), &ours), net(Some(SECRET), &theirs));
    let listener = listening.listen("127.0.0.1", 0).expect("a listener");
    // The side that dials sees first that the listener's certificate is not of its CA.
    let error = dialing.dial("127.0.0.1", listener.port(), PATIENCE).err().expect("a refusal");
    assert_eq!(error.kind, ErrorKind::Io, "{error}");
    assert!(error.message.starts_with(&format!("TLS with 127.0.0.1:{}: ", listener.port())), "{error}");
    wait_until("the listener has counted the peer", || listener.rejected() == 1);

    // A key that is not that of the certificate is found when the files are read, not at the first connection.
    let mixed = TlsFiles { key: theirs.key.clone(), ..ours.clone() };
    let error = Net::new(Security { secret: None, tls: Some(mixed) }).err().expect("a refusal");
    assert_eq!(error.kind, ErrorKind::Invalid, "{error}");
    assert!(error.message.starts_with("the TLS files do not fit together: "), "{error}");
}

#[test]
fn files_that_cannot_be_used_are_named() {
    let folder = TempDir::new().expect("a folder");
    let path = |name: &str| folder.path().join(name);
    let files = TlsFiles { cert: path("node.crt"), key: path("node.key"), ca: path("ca.crt") };
    let refusal = || Net::new(Security { secret: None, tls: Some(files.clone()) }).err().expect("a refusal");

    let error = refusal();
    assert_eq!(error.kind, ErrorKind::Invalid, "{error}");
    assert!(error.message.contains("node.crt"), "{error}");

    // A file that is there and holds no certificate.
    std::fs::write(&files.cert, "not a certificate\n").expect("the file is written");
    let error = refusal();
    assert_eq!(error.kind, ErrorKind::Invalid, "{error}");
    assert!(error.message.contains("node.crt") && error.message.contains("holds no certificate"), "{error}");
}
