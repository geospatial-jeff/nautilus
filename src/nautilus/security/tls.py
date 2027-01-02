"""Where the certificate files for mutual TLS between the processes of a run are.

TLS is optional and comes on top of the cluster secret: the secret says who may take part, and TLS keeps others from
reading or changing what crosses a network that is not trusted. This module only finds the three files. The engine
reads them and makes the connections, so nothing here opens a file or knows a certificate.
"""

from __future__ import annotations

import os

_CERT = "NAUTILUS_CLUSTER_TLS_CERT"
_KEY = "NAUTILUS_CLUSTER_TLS_KEY"
_CA = "NAUTILUS_CLUSTER_TLS_CA"


def tls_from_env() -> tuple[str, str, str] | None:
    """The paths of the certificate of this process, of its key, and of the authority that signed the certificates of
    all processes, in PEM: ``NAUTILUS_CLUSTER_TLS_CERT``, ``NAUTILUS_CLUSTER_TLS_KEY`` and ``NAUTILUS_CLUSTER_TLS_CA``.
    ``None`` if none of the three is set, which means no TLS.

    Raises ``ValueError`` if only some are set, because the connections would then be made without TLS and nobody
    would notice.
    """
    cert, key, ca = os.environ.get(_CERT), os.environ.get(_KEY), os.environ.get(_CA)
    if not (cert or key or ca):
        return None
    if not (cert and key and ca):
        raise ValueError(
            f"TLS is half-configured: set all of {_CERT}, {_KEY}, {_CA} (or none). "
            f"got cert={bool(cert)} key={bool(key)} ca={bool(ca)}"
        )
    return cert, key, ca


__all__ = ["tls_from_env"]
