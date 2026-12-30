"""The packaged dashboard HTML is served, stays facts-only and has a panel for what the engine records, and the static
report viewer serves a saved report. No test opens a browser, so none sees the page drawn."""

import asyncio
import contextlib
import json
import re
import subprocess
import sys
import urllib.request
from typing import Any

import pytest

from nautilus.telemetry import METRIC_SPECS, live
from nautilus.telemetry.catalog import BANNED_ANALYSIS_WORDS
from nautilus.telemetry.live import load_dashboard_html, open_in_browser, serve_report

_WORD = re.compile(r"[a-z_]+")


def test_dashboard_html_is_packaged_and_facts_only() -> None:
    html = load_dashboard_html().decode()
    assert "<title>nautilus telemetry</title>" in html
    assert "/api/telemetry.json" in html
    tokens = set(_WORD.findall(html.lower()))
    leaked = tokens & BANNED_ANALYSIS_WORDS
    assert not leaked, f"the dashboard shows verdicts, not just facts: {sorted(leaked)}"


def test_dashboard_html_asks_only_for_metrics_that_exist() -> None:
    # A metric that is renamed would leave an empty card, which nothing else notices.
    html = load_dashboard_html().decode()
    groups = "|".join({name.split(".")[0] for name in METRIC_SPECS})
    asked = set(re.findall(rf'"((?:{groups})\.[a-z_]+)"', html))
    assert {"run.splits_admitted", "output.groups_closed", "io.requests"} <= asked
    assert {"memory.paid_bytes", "runtime.step_micros", "process.cpu_percent"} <= asked
    # Of a run on several processes: what each sent the others.
    assert {"transport.bytes_sent", "transport.waiting_bytes"} <= asked
    assert asked <= set(METRIC_SPECS)


def test_dashboard_html_renders_its_panels() -> None:
    html = load_dashboard_html().decode()
    for panel in ("progress", "hardware", "operators", "activity", "flow", "plan", "errors"):
        assert f"<h2>{panel}</h2>" in html
    for card in ("open fds", "threads", "host CPU %", "host mem %", "net out (KB)", "net in (KB)"):
        assert card in html
    # A run that fails must not be missed below a long plan.
    assert html.index("<h2>errors</h2>") < html.index("<h2>progress</h2>")
    # Dots ride each edge (getPointAtLength along the path), and the motion yields to reduced-motion.
    for anim in ("requestAnimationFrame", "getPointAtLength", "prefers-reduced-motion"):
        assert anim in html


def test_dashboard_html_makes_the_end_obvious() -> None:
    html = load_dashboard_html().decode()
    # A finished run must be unmissable: a full-width, color-coded status bar (not just the small header
    # pill), the text, and a browser-tab title that flips so it reads from another tab.
    assert 'id="statusbar"' in html
    assert "document.title" in html
    for text in ("run complete", "run failed", "run cancelled"):
        assert text in html
    # A mid-run disconnect is a distinct state, not silently frozen numbers or a false "complete".
    assert "statusbar.stale" in html


@pytest.mark.parametrize(("saved", "status"), [({}, "completed"), ({"status": "failed"}, "failed")])
def test_static_report_viewer_serves_saved_report(saved: dict[str, Any], status: str) -> None:
    async def view() -> tuple[bytes, bytes]:
        ready: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        text = json.dumps({"run_id": "run-x", **saved})
        task = asyncio.create_task(serve_report(text, port=0, on_ready=ready.set_result))
        try:
            url = await asyncio.wait_for(ready, 5)
            body = await asyncio.to_thread(_read, url + "api/telemetry.json")
            return body, await asyncio.to_thread(_read, url)
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    body, index = asyncio.run(view())
    doc = json.loads(body)
    assert (doc["run_id"], doc["status"]) == ("run-x", status)
    # GET / serves the dashboard HTML
    assert b"nautilus telemetry" in index


def _read(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=5) as answer:
        content: bytes = answer.read()
        return content


def test_a_host_without_a_browser_is_no_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(url: str) -> bool:
        raise OSError(f"no display for {url}")

    monkeypatch.setattr(live.webbrowser, "open", refuse)
    open_in_browser("http://127.0.0.1:1/")


def test_importing_nautilus_does_not_import_the_server() -> None:
    code = "import sys, nautilus; print({'nautilus.telemetry.live', 'nautilus.security'} & set(sys.modules))"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "set()"
