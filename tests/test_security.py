"""The token of the dashboard and the fail-closed bind rule. Each failure mode is asserted, not just the happy path."""

import base64
import pathlib
import urllib.error
import urllib.request
from collections.abc import Iterator

import pytest

from nautilus.security import dashboard_token, is_loopback
from nautilus.security.secret import SecretError
from nautilus.telemetry.live import LiveServer, StaticSnapshotSource

TOKEN = "sekrit-tökén:with-a-colon"


@pytest.fixture(autouse=True)
def no_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NAUTILUS_DASHBOARD_TOKEN", raising=False)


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
