//! The handshake with the cluster secret, made once on a connection before the first frame.
//!
//! Both sides prove that they hold the secret, and neither sends it: the listener sends a random nonce, the caller
//! answers with a nonce of its own and an HMAC over both, and the listener answers with another HMAC over both. A
//! recorded exchange is of no use on another connection, because both nonces are new each time.
//!
//! What must not be broken here:
//!
//! - **The messages have fixed sizes,** so nothing is allocated for a peer that has not proved the secret.
//! - **A proof is compared in constant time,** so the time of a refusal says nothing about the right proof.
//! - **The bytes and the messages are those of the Python engine on the branch `main`.** `conformance/vectors.json`
//!   holds a proof that it computed, and a test of this crate computes the same one.

use std::io;
use std::time::Duration;

use aws_lc_rs::{constant_time, hmac, rand};
use nautilus_core::{Error, Result};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::time::timeout;

/// Keeps a proof apart from any other use of the same secret.
const VERSION: &[u8] = b"nautilus-auth-v1";
/// What a listener with a secret sends first. Other first bytes are not a listener of this engine.
pub(crate) const MAGIC: &[u8] = b"NAUS";
const NONCE: usize = 32;
/// Bytes of a proof: an HMAC-SHA256.
const PROOF: usize = 32;
/// The shortest secret that [`Net::new`](crate::Net::new) accepts.
pub(crate) const SHORTEST_SECRET: usize = 16;
/// How long the other side may take for its part of the handshake.
pub(crate) const LIMIT: Duration = Duration::from_secs(10);
/// How long a listener gives TLS, the handshake and the first frame together. It is more than [`LIMIT`], so that a
/// caller whose settings do not fit comes to the end of its own limit first, and is told the same each time; with
/// equal limits it was told now that the time was over and now that the listener had closed.
pub(crate) const LISTENER_LIMIT: Duration = Duration::from_secs(12);

/// What a side sends to prove that it holds `secret`: an HMAC-SHA256 over both nonces and `tag`, which is `b"C"` for
/// the caller and `b"S"` for the listener, so that neither proof can be sent back as the other.
pub fn proof(secret: &[u8], server_nonce: &[u8], client_nonce: &[u8], tag: &[u8]) -> [u8; PROOF] {
    let mut context = hmac::Context::with_key(&hmac::Key::new(hmac::HMAC_SHA256, secret));
    for part in [VERSION, server_nonce, client_nonce, tag] {
        context.update(part);
    }
    let mut proof = [0; PROOF];
    proof.copy_from_slice(context.sign().as_ref());
    proof
}

fn nonce() -> Result<[u8; NONCE]> {
    let mut nonce = [0; NONCE];
    rand::fill(&mut nonce).map_err(|_| Error::internal("the system gave no random bytes for a handshake"))?;
    Ok(nonce)
}

/// The listener's side: asks the caller for its proof and answers with its own. An error of kind `Invalid` if the
/// caller does not prove the secret within [`LIMIT`]; the caller is then sent nothing more.
pub(crate) async fn server<S: AsyncRead + AsyncWrite + Unpin>(stream: &mut S, secret: &[u8]) -> Result<()> {
    let unfinished = |cause: String| Error::invalid(format!("peer did not complete the handshake: {cause}"));
    let exchange = async {
        let failed = |error: io::Error| unfinished(error.to_string());
        let server_nonce = nonce()?;
        stream.write_all(&[MAGIC, &server_nonce[..]].concat()).await.map_err(failed)?;
        stream.flush().await.map_err(failed)?;
        let mut reply = [0; NONCE + PROOF];
        stream.read_exact(&mut reply).await.map_err(failed)?;
        let (client_nonce, client_proof) = reply.split_at(NONCE);
        let expected = proof(secret, &server_nonce, client_nonce, b"C");
        if constant_time::verify_slices_are_equal(client_proof, &expected).is_err() {
            return Err(Error::invalid("peer failed authentication (wrong cluster secret)"));
        }
        stream.write_all(&proof(secret, &server_nonce, client_nonce, b"S")).await.map_err(failed)?;
        stream.flush().await.map_err(failed)
    };
    timeout(LIMIT, exchange).await.unwrap_or_else(|_| Err(unfinished("timed out".to_string())))
}

/// The caller's side: answers the listener and checks the listener's proof, so that a listener which does not hold
/// the secret is refused too. An error of kind `Invalid` if the handshake is not complete within [`LIMIT`]. The
/// messages name no address: whoever dialed knows it.
pub(crate) async fn client<S: AsyncRead + AsyncWrite + Unpin>(stream: &mut S, secret: &[u8]) -> Result<()> {
    let exchange = async {
        // A listener that refuses a proof closes the connection and says nothing.
        let failed = |error: io::Error| match error.kind() {
            io::ErrorKind::UnexpectedEof => Error::invalid("peer closed during the handshake"),
            _ => Error::invalid(format!("handshake did not complete: {error}")),
        };
        let mut hello = [0; 4 + NONCE];
        stream.read_exact(&mut hello).await.map_err(failed)?;
        let (magic, server_nonce) = hello.split_at(4);
        if magic != MAGIC {
            let magic = python_repr(magic);
            return Err(Error::invalid(format!("not a nautilus authenticated endpoint (magic {magic})")));
        }
        let client_nonce = nonce()?;
        let reply = [&client_nonce[..], &proof(secret, server_nonce, &client_nonce, b"C")[..]].concat();
        stream.write_all(&reply).await.map_err(failed)?;
        stream.flush().await.map_err(failed)?;
        let mut server_proof = [0; PROOF];
        stream.read_exact(&mut server_proof).await.map_err(failed)?;
        let expected = proof(secret, server_nonce, &client_nonce, b"S");
        if constant_time::verify_slices_are_equal(&server_proof, &expected).is_err() {
            return Err(Error::invalid("server failed authentication (wrong cluster secret or impostor)"));
        }
        Ok(())
    };
    let timed_out = || Err(Error::invalid("handshake did not complete: timed out"));
    timeout(LIMIT, exchange).await.unwrap_or_else(|_| timed_out())
}

/// Bytes as Python prints them, which is how the message of `main` shows what came in place of [`MAGIC`].
fn python_repr(bytes: &[u8]) -> String {
    let quote = if bytes.contains(&b'\'') && !bytes.contains(&b'"') { '"' } else { '\'' };
    let mut text = format!("b{quote}");
    for byte in bytes {
        match *byte {
            b'\\' => text.push_str("\\\\"),
            b'\t' => text.push_str("\\t"),
            b'\n' => text.push_str("\\n"),
            b'\r' => text.push_str("\\r"),
            byte if byte as char == quote => text.extend(['\\', quote]),
            0x20..=0x7e => text.push(*byte as char),
            other => text.push_str(&format!("\\x{other:02x}")),
        }
    }
    text.push(quote);
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_are_shown_as_python_shows_them() {
        assert_eq!(python_repr(b"HTTP"), "b'HTTP'");
        assert_eq!(python_repr(&[0, 0xff, b'\n', b'\\']), "b'\\x00\\xff\\n\\\\'");
        assert_eq!(python_repr(b"it's"), "b\"it's\"");
        assert_eq!(python_repr(b"'\"ab"), "b'\\'\"ab'");
    }

    #[test]
    fn a_proof_depends_on_every_part() {
        let (secret, one, two) = (b"a-secret-of-sixteen-bytes", [1u8; NONCE], [2u8; NONCE]);
        let right = proof(secret, &one, &two, b"C");
        assert_eq!(right, proof(secret, &one, &two, b"C"));
        assert_ne!(right, proof(secret, &one, &two, b"S"));
        assert_ne!(right, proof(secret, &two, &one, b"C"));
        assert_ne!(right, proof(b"another-secret-of-16", &one, &two, b"C"));
    }
}
