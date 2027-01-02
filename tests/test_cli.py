"""Tests for the stdlib CLI: ``version``, ``run``, ``explain``, and ``worker``."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import nautilus as nt
from nautilus.cli import main


def _write_module(tmp_path: pathlib.Path) -> tuple[pathlib.Path, str]:
    data = tmp_path / "data.parquet"
    pq.write_table(pa.table({"k": [1, 1, 2, 2], "v": [10.0, 20.0, 30.0, 40.0]}), data)
    mod = tmp_path / "my_job.py"
    mod.write_text(f"""
import nautilus as nt
from nautilus import col

def totals():
    return nt.read_parquet({str(data)!r}).group_by("k").agg(total=col("v").sum(), n=nt.count())

def bad():
    return 42
""")
    return mod, "my_job:totals"


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    main(["version"])
    assert capsys.readouterr().out.strip() == nt.__version__


def test_run_and_save_report(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, target = _write_module(tmp_path)
    monkeypatch.chdir(tmp_path)
    report_path = tmp_path / "report.json"
    main(["run", target, "--threads", "2", "--save", str(report_path), "--show", "summary"])
    out = capsys.readouterr().out
    assert "status=completed" in out
    assert "rows_in=4" in out
    saved = json.loads(report_path.read_text())
    assert saved["status"] == "completed"
    assert saved["summary"]["total_rows_in"] == 4


def test_explain(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, target = _write_module(tmp_path)
    monkeypatch.chdir(tmp_path)
    main(["explain", target, "--threads", "2"])
    out = capsys.readouterr().out
    assert "sum of v" in out


def test_bad_target_exits_nonzero(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_module(tmp_path)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["run", "my_job:bad"])
    assert exc.value.code == 1
    assert "error:" in capsys.readouterr().err


def test_worker_refuses_nonloopback_without_secret(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("NAUTILUS_CLUSTER_SECRET", raising=False)
    with pytest.raises(SystemExit) as exc:
        main(["worker", "--listen", "0.0.0.0:9000", "--advertise", "worker-0"])
    assert exc.value.code == 1
    assert "NAUTILUS_CLUSTER_SECRET" in capsys.readouterr().err


def test_worker_starts_and_passes_healthcheck() -> None:
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "nautilus",
            "worker",
            "--listen",
            "127.0.0.1:0",
            "--bind",
            "127.0.0.1",
            "--advertise",
            "127.0.0.1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline().strip()
        assert line.startswith("listening on 127.0.0.1:"), line
        addr = line.split()[-1]
        check = subprocess.run(
            [sys.executable, "-m", "nautilus", "worker", "--healthcheck", addr],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert check.returncode == 0
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    assert proc.stderr is not None
    err = proc.stderr.read()
    assert "worker daemon started" in err
    assert "worker daemon stopped" in err


def test_worker_json_logs_on_stderr(tmp_path: pathlib.Path) -> None:
    data = tmp_path / "data.parquet"
    pq.write_table(pa.table({"k": [1, 1, 2, 2], "v": [10.0, 20.0, 30.0, 40.0]}), data)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "nautilus",
            "worker",
            "--listen",
            "127.0.0.1:0",
            "--bind",
            "127.0.0.1",
            "--advertise",
            "127.0.0.1",
            "--log-format",
            "json",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        line = proc.stdout.readline().strip()
        assert line.startswith("listening on 127.0.0.1:"), line
        host, _, port_str = line.split()[-1].rpartition(":")
        nt.read_parquet(data).group_by("k").agg(s=nt.col("v").sum()).collect(
            threads=1, daemons=[(host, int(port_str))]
        )
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    assert proc.stderr is not None
    records = [json.loads(raw) for raw in proc.stderr.read().splitlines() if raw.strip()]
    messages = [rec["fields"]["message"] for rec in records]
    assert "worker daemon started" in messages
    assert "run prepared" in messages
    assert "run finished" in messages
    assert "worker daemon stopped" in messages
