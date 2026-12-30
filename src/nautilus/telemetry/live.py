"""A live telemetry endpoint: this process serves its own telemetry over HTTP.

A stdlib HTTP server on a daemon thread exposes the live
:class:`~nautilus.telemetry.report.RunReport` as JSON, plus the dashboard HTML.

Each request takes a snapshot of its own on the thread that answers it, which the engine allows at any time and does
not wait for. The run has a thread of its own as well, so that the event loop stays free. Only the main thread hears
Ctrl-C, so whatever stops :func:`serve_graph` has to end the run through its
:class:`~nautilus.telemetry.RecorderRegistry`, and wait for it.

``nautilus.telemetry`` does not import this module, so ``import nautilus`` loads no HTTP server.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import hmac
import json
import sys
import threading
import time
import webbrowser
from collections.abc import Callable, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Protocol

from nautilus._dataset import Dataset, Output, run
from nautilus.security import dashboard_token, is_loopback
from nautilus.security.secret import SecretError
from nautilus.telemetry import RecorderRegistry, TelemetryConfig

_FALLBACK_HTML = b"""<!doctype html><html><head><meta charset=utf-8><title>nautilus</title></head>
<body><h1>nautilus telemetry</h1><p>Live report at <a href="/api/telemetry.json">/api/telemetry.json</a>.
The full dashboard HTML is not packaged in this build.</p></body></html>"""


def load_dashboard_html() -> bytes:
    path = Path(__file__).parent / "dashboard.html"
    return path.read_bytes() if path.exists() else _FALLBACK_HTML


def open_in_browser(url: str) -> None:
    """Best-effort: open ``url`` in a browser, but never fail the run for it — a headless host (SSH, CI,
    no display) has no browser to launch, and the URL is printed regardless."""
    with contextlib.suppress(Exception):
        webbrowser.open(url)


class Snapshotter(Protocol):
    """Anything the server can ask for a JSON report body. It is asked from several threads at once."""

    def render_json(self) -> str: ...


class StaticSnapshotSource:
    """Serves a fixed report (for ``nautilus serve --report``)."""

    def __init__(self, json_text: str) -> None:
        self._text = json_text

    def render_json(self) -> str:
        return self._text


class SnapshotSource:
    """Serves the report of this moment of the run that writes to ``registry``."""

    def __init__(self, registry: RecorderRegistry) -> None:
        self._registry = registry

    def render_json(self) -> str:
        doc = self._registry.report().to_dict()
        doc["sampled_at_micros"] = time.time_ns() // 1000
        return json.dumps(doc, sort_keys=True)


class _Server(ThreadingHTTPServer):
    allow_reuse_address = True  # so relaunch on the same port works after an abrupt exit
    daemon_threads = True
    request_queue_size = (
        128  # absorb a burst of concurrent pollers (many tabs) instead of RST-ing them
    )


def _presented_token(header: str) -> bytes | None:
    """The token in an ``Authorization`` header, or ``None`` if there is none in it."""
    scheme, _, value = header.partition(" ")
    if scheme.lower() == "bearer":
        return value.encode("latin-1")  # how http.server decoded the bytes of the header
    if scheme.lower() == "basic":
        with contextlib.suppress(ValueError):
            return base64.b64decode(value).partition(b":")[2]
    return None


def _handler_class(
    source: Snapshotter, html: bytes, token: str | None
) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass  # quiet

        def _send(self, code: int, ctype: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if code == 401:
                # A browser asks for a password because of this, and sends it with every later request.
                self.send_header("WWW-Authenticate", 'Basic realm="nautilus", charset="UTF-8"')
            self.end_headers()
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(body)

        def _authorized(self) -> bool:
            # When a token is configured, every route but the health probe needs it: as `Authorization: Bearer
            # <token>`, or as the password of a browser, with any user name. No token ⇒ open (the
            # loopback-only default).
            if token is None:
                return True
            presented = _presented_token(self.headers.get("Authorization", ""))
            if presented is None:
                return False
            # Compare fixed-width digests so neither the token's length nor the match boundary is timeable.
            return hmac.compare_digest(
                hashlib.sha256(presented).digest(), hashlib.sha256(token.encode()).digest()
            )

        def do_GET(self) -> None:  # noqa: N802 (stdlib handler API)
            path = self.path.split("?", 1)[0]
            if path == "/healthz":
                self._send(200, "text/plain", b"ok")
                return
            if not self._authorized():
                self._send(401, "text/plain", b"unauthorized: set Authorization: Bearer <token>")
                return
            if path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", html)
            elif path == "/api/telemetry.json":
                try:
                    body = source.render_json().encode()
                except Exception as e:  # never crash the server thread
                    self._send(500, "application/json", json.dumps({"error": str(e)}).encode())
                else:
                    self._send(200, "application/json", body)
            else:
                self._send(404, "text/plain", b"not found")

    return Handler


class LiveServer:
    """A daemon-thread HTTP server. Pure reader — it only ever calls ``source.render_json()``.

    Raises :class:`~nautilus.security.secret.SecretError` if ``host`` can be reached from another machine and
    ``NAUTILUS_DASHBOARD_TOKEN`` is not set, and ``OSError`` if the port cannot be bound.
    """

    def __init__(
        self, source: Snapshotter, html: bytes, *, host: str = "127.0.0.1", port: int = 8787
    ) -> None:
        # The report exposes the whole run; on a non-loopback bind it must be token-gated (fail-closed),
        # so an exposed dashboard is never open. Loopback (the default) needs no token.
        token = dashboard_token()
        if token is None and not is_loopback(host):
            raise SecretError(
                f"refusing to serve the dashboard on {host!r} (non-loopback) without a token: set "
                f"NAUTILUS_DASHBOARD_TOKEN, or bind 127.0.0.1"
            )
        self._httpd = _Server((host, port), _handler_class(source, html, token))
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._stopped = False
        self.host = host
        self.port = int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2.0)


def _print_failure(error: Exception, url: str) -> None:
    print(
        f"{type(error).__name__}: {error}\n"
        f"the dashboard stays up at {url} to show the error; press Ctrl-C to stop",
        file=sys.stderr,
    )


async def serve_graph(
    graph: Dataset | Sequence[Output],
    *,
    threads: int | None = None,
    memory: int | str | None = None,
    telemetry: TelemetryConfig | None = None,
    daemons: list[tuple[str, int]] | None = None,
    host: str = "127.0.0.1",
    port: int = 8787,
    linger: bool = True,
    max_seconds: float | None = None,
    open_browser: bool = False,
    on_ready: Callable[[str], None] | None = None,
    on_failed: Callable[[Exception, str], None] = _print_failure,
) -> None:
    """Serve a live dashboard while running ``graph``: the outputs that :func:`nautilus.run` takes, or a
    :class:`nautilus.Dataset`, whose rows are computed and dropped. ``threads``, ``memory``, ``telemetry`` and
    ``daemons`` are those of :func:`nautilus.run`. With ``daemons`` the dashboard shows the worker daemons as well,
    each as it was when it last sent its figures.

    When the run is over this keeps serving the final report (with ``linger``) until cancelled. ``max_seconds`` caps
    the whole session, the run included. Cancellation (Ctrl-C from the CLI) and ``max_seconds`` end a run that is
    under way, which then leaves no output, and free the port.

    If the run fails, this raises at its end what :func:`nautilus.run` raised, with the report as ``.telemetry``, also
    when it is cancelled then. If it lingers, ``on_failed`` is called at once with that error and the URL; the default
    prints both to stderr. It does not linger if the report has no error to show: nothing is recorded at ``Tier.OFF``, or
    an argument was refused before the run began.

    Before the run begins this raises what :class:`LiveServer` raises.
    """
    registry = RecorderRegistry()
    server = LiveServer(SnapshotSource(registry), load_dashboard_html(), host=host, port=port)
    server.start()
    if on_ready is not None:
        on_ready(server.url)
    if open_browser:
        open_in_browser(server.url)

    def compute() -> None:
        if isinstance(graph, Dataset):
            graph.run(
                threads=threads,
                memory=memory,
                telemetry=telemetry,
                registry=registry,
                daemons=daemons,
            )
        else:
            run(
                graph,
                threads=threads,
                memory=memory,
                telemetry=telemetry,
                registry=registry,
                daemons=daemons,
            )

    run_task = asyncio.create_task(asyncio.to_thread(compute))
    failure: Exception | None = None

    async def drive() -> None:
        nonlocal failure
        # Not `await run_task`: a cancellation would pass on to it, and it would seem to be over while its thread
        # computes on.
        await asyncio.wait({run_task})
        try:
            run_task.result()
        except Exception as error:
            failure = error
            if not linger or not registry.report().errors:
                return
            on_failed(error, server.url)
        if linger:
            await asyncio.Event().wait()  # serve the final report until cancelled

    drive_task = asyncio.create_task(drive())
    try:
        if max_seconds is not None:
            with contextlib.suppress(TimeoutError, asyncio.CancelledError):
                await asyncio.wait_for(drive_task, timeout=max_seconds)
        else:
            await drive_task
    except asyncio.CancelledError:
        if failure is None:
            raise
    finally:
        registry.cancel()
        drive_task.cancel()
        with contextlib.suppress(BaseException):
            await asyncio.gather(drive_task, run_task, return_exceptions=True)
        server.stop()
    if failure is not None:
        raise failure


async def serve_report(
    report_json: str,
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
    on_ready: Callable[[str], None] | None = None,
) -> None:
    """Serve a saved report JSON statically in the dashboard until cancelled (``nautilus serve``)."""
    doc = json.loads(report_json)
    doc.setdefault("status", "completed")  # reports before schema version 4 have none
    server = LiveServer(
        StaticSnapshotSource(json.dumps(doc, sort_keys=True)),
        load_dashboard_html(),
        host=host,
        port=port,
    )
    server.start()
    if on_ready is not None:
        on_ready(server.url)
    try:
        await asyncio.Event().wait()
    finally:
        server.stop()
