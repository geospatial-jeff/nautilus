"""The secret and certificate files of a cluster, and the fail-closed bind rule."""

import pathlib

import pytest

from nautilus.security import (
    cluster_secret,
    is_loopback,
    require_secret_for_bind,
    tls_from_env,
)
from nautilus.security.secret import SecretError

SECRET = b"0123456789abcdef"  # 16 bytes, the fewest that a cluster secret may have
TLS = ("NAUTILUS_CLUSTER_TLS_CERT", "NAUTILUS_CLUSTER_TLS_KEY", "NAUTILUS_CLUSTER_TLS_CA")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("NAUTILUS_CLUSTER_SECRET", *TLS):
        monkeypatch.delenv(name, raising=False)


def test_loopback_recognized() -> None:
    assert is_loopback("127.0.0.1") and is_loopback("localhost") and is_loopback("::1")
    assert not is_loopback("0.0.0.0") and not is_loopback("") and not is_loopback("::")
    assert not is_loopback("0:0:0:0:0:0:0:0") and not is_loopback(" 127.0.0.1 ")


@pytest.mark.parametrize("host", ["0.0.0.0", "", "::", "192.0.2.1"])
def test_a_daemon_must_have_a_secret_to_listen_for_other_machines(host: str) -> None:
    with pytest.raises(SecretError, match="without a cluster secret") as refused:
        require_secret_for_bind(host, None)
    assert repr(host) in str(refused.value) and "NAUTILUS_CLUSTER_SECRET" in str(refused.value)
    require_secret_for_bind(host, SECRET)


def test_a_daemon_on_this_machine_alone_needs_no_secret() -> None:
    require_secret_for_bind("127.0.0.1", None)
    require_secret_for_bind("localhost", None)


def test_cluster_secret_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    assert cluster_secret() is None
    monkeypatch.setenv("NAUTILUS_CLUSTER_SECRET", SECRET.decode())
    assert cluster_secret() == SECRET


@pytest.mark.parametrize(("value", "size"), [("", 0), ("0123456789abcde", 15), ("ö" * 7, 14)])
def test_a_short_cluster_secret_is_refused(
    monkeypatch: pytest.MonkeyPatch, value: str, size: int
) -> None:
    monkeypatch.setenv("NAUTILUS_CLUSTER_SECRET", value)
    with pytest.raises(SecretError, match=f"cluster secret is {size} bytes; use at least 16"):
        cluster_secret()


def test_cluster_secret_from_file(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    file = tmp_path / "secret"
    monkeypatch.setenv("NAUTILUS_CLUSTER_SECRET", f"@{file}")
    with pytest.raises(SecretError) as unread:
        cluster_secret()
    assert f"NAUTILUS_CLUSTER_SECRET=@{file} could not be read" in str(unread.value)
    file.write_bytes(b"\n")
    with pytest.raises(SecretError, match="cluster secret is 0 bytes"):
        cluster_secret()
    file.write_bytes(b"  " + SECRET + b"\n")
    assert cluster_secret() == SECRET
    file.write_bytes(bytes(range(200, 216)))
    assert cluster_secret() == bytes(range(200, 216))


def test_tls_is_off_when_no_file_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    assert tls_from_env() is None
    for name in TLS:
        monkeypatch.setenv(name, "")
    assert tls_from_env() is None


def test_tls_names_the_three_files(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, path in zip(TLS, ("node.crt", "node.key", "ca.crt"), strict=True):
        monkeypatch.setenv(name, path)
    assert tls_from_env() == ("node.crt", "node.key", "ca.crt")


@pytest.mark.parametrize("missing", TLS)
def test_tls_half_configured_is_refused(monkeypatch: pytest.MonkeyPatch, missing: str) -> None:
    for name in TLS:
        if name != missing:
            monkeypatch.setenv(name, "file.pem")
    with pytest.raises(ValueError, match="TLS is half-configured: set all of") as refused:
        tls_from_env()
    said = {"cert": TLS[0], "key": TLS[1], "ca": TLS[2]}
    for word, name in said.items():
        assert f"{word}={name != missing}" in str(refused.value)
