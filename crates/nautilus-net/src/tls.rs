//! TLS for the connections of a run, with certificates that both sides present.
//!
//! The handshake with the cluster secret keeps out whoever does not hold the secret, and it protects nothing that
//! follows it. On a network where others can read or change what crosses, TLS adds that.
//!
//! What must not be broken here:
//!
//! - **Both sides present a certificate and accept only one that the CA has signed.** A listener therefore refuses a
//!   caller without a certificate before it reads a byte of the engine.
//! - **The caller does not compare the name in the certificate with the host that it dialed.** Processes are dialed
//!   by the names of a service or by bare addresses, which no certificate of a node lists; that the CA signed the
//!   certificate is what says that the node belongs to the cluster.
//! - **The provider of the cryptography is named for every configuration.** rustls otherwise takes the default of
//!   the process, which another library of the same process may have set or may set later.
//!
//! Nothing here revokes a certificate: it is accepted for as long as it is valid and the CA has signed it. To shut
//! out one node, change the CA or the cluster secret.

use std::fmt;
use std::path::Path;
use std::sync::Arc;

use nautilus_core::{Error, Result};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::client::verify_server_cert_signed_by_trust_anchor;
use rustls::crypto::{WebPkiSupportedAlgorithms, verify_tls12_signature, verify_tls13_signature};
use rustls::server::{ParsedCertificate, WebPkiClientVerifier};
use rustls::{ClientConfig, DigitallySignedStruct, RootCertStore, ServerConfig, SignatureScheme};
use rustls_pki_types::pem::PemObject;
use rustls_pki_types::{CertificateDer, PrivateKeyDer, ServerName, UnixTime};
use tokio::net::TcpStream;
use tokio_rustls::{TlsAcceptor, TlsConnector, client, server};

use crate::TlsFiles;

/// Accepts the certificate of a listener if the CA has signed it, whatever name it carries.
struct SignedByCa {
    roots: Arc<RootCertStore>,
    algorithms: WebPkiSupportedAlgorithms,
}

impl fmt::Debug for SignedByCa {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SignedByCa")
    }
}

impl ServerCertVerifier for SignedByCa {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        now: UnixTime,
    ) -> std::result::Result<ServerCertVerified, rustls::Error> {
        let certificate = ParsedCertificate::try_from(end_entity)?;
        verify_server_cert_signed_by_trust_anchor(&certificate, &self.roots, intermediates, now, self.algorithms.all)?;
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        certificate: &CertificateDer<'_>,
        signature: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls12_signature(message, certificate, signature, &self.algorithms)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        certificate: &CertificateDer<'_>,
        signature: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls13_signature(message, certificate, signature, &self.algorithms)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.algorithms.supported_schemes()
    }
}

/// The TLS settings of one process, for the connections it accepts and for those it dials.
pub(crate) struct Tls {
    acceptor: TlsAcceptor,
    connector: TlsConnector,
}

fn certificates(path: &Path, what: &str) -> Result<Vec<CertificateDer<'static>>> {
    let wrong = |cause: String| Error::invalid(format!("the TLS {what} {}: {cause}", path.display()));
    let read = CertificateDer::pem_file_iter(path).map_err(|error| wrong(error.to_string()))?;
    let certificates = read.collect::<std::result::Result<Vec<_>, _>>().map_err(|error| wrong(error.to_string()))?;
    if certificates.is_empty() {
        return Err(wrong("the file holds no certificate".to_string()));
    }
    Ok(certificates)
}

impl Tls {
    /// Reads the three files. An error of kind `Invalid` names the file that cannot be read or does not hold what
    /// it should, and the files that do not fit together: no connection would work with them.
    pub(crate) fn load(files: &TlsFiles) -> Result<Tls> {
        let wrong = |cause: String| Error::invalid(format!("the TLS files do not fit together: {cause}"));
        let chain = certificates(&files.cert, "certificate")?;
        let key = PrivateKeyDer::from_pem_file(&files.key)
            .map_err(|error| Error::invalid(format!("the TLS key {}: {error}", files.key.display())))?;
        let mut roots = RootCertStore::empty();
        for certificate in certificates(&files.ca, "CA")? {
            let unusable = |error: rustls::Error| Error::invalid(format!("the TLS CA {}: {error}", files.ca.display()));
            roots.add(certificate).map_err(unusable)?;
        }
        let roots = Arc::new(roots);
        let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());

        let callers = WebPkiClientVerifier::builder_with_provider(roots.clone(), provider.clone())
            .build()
            .map_err(|error| wrong(error.to_string()))?;
        let server = ServerConfig::builder_with_provider(provider.clone())
            .with_safe_default_protocol_versions()
            .map_err(|error| wrong(error.to_string()))?
            .with_client_cert_verifier(callers)
            .with_single_cert(chain.clone(), key.clone_key())
            .map_err(|error| wrong(error.to_string()))?;

        let listeners = SignedByCa { roots, algorithms: provider.signature_verification_algorithms };
        let client = ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|error| wrong(error.to_string()))?
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(listeners))
            .with_client_auth_cert(chain, key)
            .map_err(|error| wrong(error.to_string()))?;

        Ok(Tls { acceptor: TlsAcceptor::from(Arc::new(server)), connector: TlsConnector::from(Arc::new(client)) })
    }

    /// The listener's side of TLS on a connection that was accepted.
    pub(crate) async fn accept(&self, tcp: TcpStream) -> std::io::Result<server::TlsStream<TcpStream>> {
        self.acceptor.accept(tcp).await
    }

    /// The caller's side of TLS on a connection to `host`.
    pub(crate) async fn connect(&self, host: &str, tcp: TcpStream) -> std::io::Result<client::TlsStream<TcpStream>> {
        // The name is only what the caller tells the listener that it dialed; no side compares it with anything. A
        // host that is no name and no address is replaced, because the connection needs none.
        let name = ServerName::try_from(host.to_string()).or_else(|_| ServerName::try_from("nautilus".to_string()));
        let name = name.map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidInput, error))?;
        self.connector.connect(name, tcp).await
    }
}
