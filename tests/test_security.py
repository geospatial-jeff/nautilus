"""The token of the dashboard, the secret and the certificate files of a cluster, and the fail-closed bind rule. Each
failure mode is asserted, not just the happy path.

That a daemon lets in only who has its secret is the engine's to test; ``tests/test_cluster_run.py`` has one run with a
secret and one with the wrong one.
"""

import base64
import pathlib
import urllib.error
import urllib.request
from collections.abc import Iterator

import pytest

from nautilus.security import (
    cluster_secret,
    dashboard_token,
    is_loopback,
    require_secret_for_bind,
    tls_from_env,
)
from nautilus.security.secret import SecretError
from nautilus.telemetry.live import LiveServer, StaticSnapshotSource

TOKEN = "sekrit-tökén:with-a-colon"
SECRET = b"0123456789abcdef"  # 16 bytes, the fewest that a cluster secret may have
TLS = ("NAUTILUS_CLUSTER_TLS_CERT", "NAUTILUS_CLUSTER_TLS_KEY", "NAUTILUS_CLUSTER_TLS_CA")


@pytest.fixture(autouse=True)
def no_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """None of the settings is there, whatever the environment of the test run has."""
    for name in ("NAUTILUS_DASHBOARD_TOKEN", "NAUTILUS_CLUSTER_SECRET", *TLS):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def guarded(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """The address of a server that wants ``TOKEN``."""
    monkeypatch.setenv("NAUTILUS_DASHBOARD_TOKEN", TOKEN)
    server = LiveServer(StaticSnapshotSource('{"ok":1}'), b"<html></html>", port=0)
    server.start()
    yield server.url
    server.stop()


def _status(url: str, authorization: bytes | None = None) -> int:
    headers = {} if authorization is None else {"Authorization": authorization.decode("latin-1")}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=5) as r:
            status: int = r.status
            return status
    except urllib.error.HTTPError as e:
        return e.code


def _basic(user: str, password: str) -> bytes:
    return b"Basic " + base64.b64encode(f"{user}:{password}".encode())


# --- the token on each request ------------------------------------------------------------------


def test_dashboard_requires_token_when_configured(guarded: str) -> None:
    assert _status(guarded + "healthz") == 200  # health probe stays open
    for path in ("", "api/telemetry.json", "nope"):  # everything else needs the token
        assert _status(guarded + path) == 401
    bearer = b"Bearer " + TOKEN.encode()
    assert _status(guarded + "api/telemetry.json", bearer) == 200


def test_a_browser_can_send_the_token_as_a_password(guarded: str) -> None:
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(guarded, timeout=5)
    assert caught.value.headers["WWW-Authenticate"].startswith("Basic ")  # so it asks for one
    for user in ("", "anybody"):
        assert _status(guarded, _basic(user, TOKEN)) == 200


@pytest.mark.parametrize(
    "authorization",
    [
        b"Bearer wrong",
        b"Bearer ",
        b"Bearer",
        TOKEN.encode(),
        _basic("", "wrong"),
        _basic(TOKEN, ""),
        b"Basic not base64",
        b"Digest " + TOKEN.encode(),
    ],
)
def test_anything_else_is_refused(guarded: str, authorization: bytes) -> None:
    assert _status(guarded, authorization) == 401


# --- fail-closed bind rule ----------------------------------------------------------------------


def test_loopback_recognized() -> None:
    assert is_loopback("127.0.0.1") and is_loopback("localhost")
    assert not is_loopback("0.0.0.0") and not is_loopback("") and not is_loopback("::")


def test_dashboard_refuses_nonloopback_bind_without_token() -> None:
    with pytest.raises(SecretError, match="without a token"):
        LiveServer(StaticSnapshotSource("{}"), b"", host="0.0.0.0", port=0)


def test_the_cluster_secret_is_no_token_for_the_dashboard(monkeypatch: pytest.MonkeyPatch) -> None:
    # Whoever may look at a run must not be able to join one, so the two settings stay apart.
    monkeypatch.setenv("NAUTILUS_CLUSTER_SECRET", SECRET.decode())
    assert dashboard_token() is None
    with pytest.raises(SecretError, match="without a token"):
        LiveServer(StaticSnapshotSource("{}"), b"", host="0.0.0.0", port=0)


@pytest.mark.parametrize("host", ["0.0.0.0", "", "::", "192.0.2.1"])
def test_a_daemon_must_have_a_secret_to_listen_for_other_machines(host: str) -> None:
    with pytest.raises(SecretError, match="without a cluster secret") as refused:
        require_secret_for_bind(host, None)
    assert repr(host) in str(refused.value) and "NAUTILUS_CLUSTER_SECRET" in str(refused.value)
    require_secret_for_bind(host, SECRET)


def test_a_daemon_on_this_machine_alone_needs_no_secret() -> None:
    require_secret_for_bind("127.0.0.1", None)
    require_secret_for_bind("localhost", None)


# --- token loading ------------------------------------------------------------------------------


@pytest.mark.parametrize(("value", "token"), [(None, None), ("", None), ("sekrit", "sekrit")])
def test_token_from_env(
    monkeypatch: pytest.MonkeyPatch, value: str | None, token: str | None
) -> None:
    if value is not None:
        monkeypatch.setenv("NAUTILUS_DASHBOARD_TOKEN", value)
    assert dashboard_token() == token


def test_token_from_file(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    file = tmp_path / "token"
    monkeypatch.setenv("NAUTILUS_DASHBOARD_TOKEN", f"@{file}")
    # A file that was named and gives no token must not leave the dashboard open.
    with pytest.raises(SecretError, match="could not be read"):
        dashboard_token()
    file.write_text("\n")
    with pytest.raises(SecretError, match="empty"):
        dashboard_token()
    file.write_text("sekrit\n")  # trailing newline is stripped
    assert dashboard_token() == "sekrit"


# --- the cluster secret -------------------------------------------------------------------------


def test_cluster_secret_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    assert cluster_secret() is None
    monkeypatch.setenv("NAUTILUS_CLUSTER_SECRET", SECRET.decode())
    assert cluster_secret() == SECRET


@pytest.mark.parametrize(("value", "size"), [("", 0), ("0123456789abcde", 15), ("ö" * 7, 14)])
def test_a_short_cluster_secret_is_refused(
    monkeypatch: pytest.MonkeyPatch, value: str, size: int
) -> None:
    # Also the empty one: a variable that was set to nothing is a mistake, and not "no secret".
    monkeypatch.setenv("NAUTILUS_CLUSTER_SECRET", value)
    with pytest.raises(SecretError, match=f"cluster secret is {size} bytes; use at least 16"):
        cluster_secret()


def test_cluster_secret_from_file(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    file = tmp_path / "secret"
    monkeypatch.setenv("NAUTILUS_CLUSTER_SECRET", f"@{file}")
    # A file that was named and gives no secret must not leave the daemon open.
    with pytest.raises(SecretError) as unread:
        cluster_secret()
    assert f"NAUTILUS_CLUSTER_SECRET=@{file} could not be read" in str(unread.value)
    file.write_bytes(b"\n")
    with pytest.raises(SecretError, match="cluster secret is 0 bytes"):
        cluster_secret()
    file.write_bytes(b"  " + SECRET + b"\n")  # What surrounds it is stripped.
    assert cluster_secret() == SECRET
    file.write_bytes(bytes(range(200, 216)))  # It need not be text.
    assert cluster_secret() == bytes(range(200, 216))


# --- the certificate files ----------------------------------------------------------------------


def test_tls_is_off_when_no_file_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    assert tls_from_env() is None
    for name in TLS:
        monkeypatch.setenv(name, "")
    assert tls_from_env() is None


def test_tls_names_the_three_files(monkeypatch: pytest.MonkeyPatch) -> None:
    # They need not exist: the engine opens them, and says so if it cannot.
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
