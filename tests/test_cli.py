"""The CLI: humans run pipelines and read telemetry; `task` prints an agent-ready prompt.

The commands run on ``jobs.py``, a module that the fixture ``pipelines`` writes into the working folder, as a user would,
or on built-in pipelines, whose inputs go to the temporary folder of the test. No test opens a browser.
The exact exit codes and the ``BadParameter`` messages are part of what is tested.

``worker`` is tested up to the call of the engine, which a fixture replaces, so that nothing listens. One test starts
real daemons, those of ``tests/test_cluster_daemon.py``, in the working folder and runs the commands on them.
"""

from __future__ import annotations

import json
import pathlib
import re
import socket
import subprocess
import sys
from collections.abc import Iterator
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import typer
from typer.core import TyperArgument, TyperGroup
from typer.testing import CliRunner

import nautilus
import test_cluster_daemon
from nautilus import _native
from nautilus.bench import load_baseline
from nautilus.cli import _memory, _parse_daemons, _split_host_port, _tier, app
from nautilus.pipelines import EXAMPLES
from nautilus.telemetry import METRIC_SPECS, Tier, live
from test_cluster_daemon import SETTINGS, Daemons

no_settings = test_cluster_daemon.no_settings  # the fixture
served = test_cluster_daemon.served  # the fixture

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Wide enough that Rich keeps each asserted message on one line.
runner = CliRunner(env={"COLUMNS": "200"})

_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_BORDER = re.compile(r"[│┃╭╮╰╯─━┏┓┗┛┌┐└┘|]")

JOBS = """
import pathlib

import nautilus as nt
from nautilus import col


def totals():
    return nt.read_parquet("input.parquet").group_by("key").agg(total=col("value").sum())


def write():
    return [totals().write_parquet("totals.parquet")]


def one_output():
    return totals().write_parquet("one.parquet")


def cells():
    images = nt.read_zarr("cells.zarr")
    return [images.group_by("y", "x").agg(mean=col("value").mean()).write_zarr("means.zarr")]


def nothing_left():
    return nt.read_parquet("input.parquet").filter(col("value") > 1000).group_by("key").agg(n=nt.count())


def wrong_name():
    return nt.read_parquet("input.parquet").group_by("[key]").agg(total=col("value").sum())


def no_file():
    return nt.read_parquet("absent.parquet").group_by("key").agg(n=nt.count())


def verb_refuses():
    return totals().filter(3)


def number():
    return 3


def leaves_a_mark():
    pathlib.Path("mark").touch()
    return totals()
"""


def _norm(text: str) -> str:
    """Rich renders a ``BadParameter`` error in a width-dependent bordered panel; strip ANSI + box borders
    and collapse whitespace so an asserted message matches regardless of terminal width or line wrapping
    (``COLUMNS`` is not always honored under CliRunner, e.g. on CI)."""
    return re.sub(r"\s+", " ", _BORDER.sub(" ", _ANSI.sub("", text)))


@pytest.fixture
def pipelines(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[pathlib.Path]:
    """The working folder, with ``jobs.py`` and a small input: ten keys whose totals are 10 to 19. No setting of the
    environment names daemons for the runs."""
    for name in SETTINGS:
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "jobs.py").write_text(JOBS)
    keys = list(range(10))
    pq.write_table(
        pa.table({"key": keys * 2, "value": [5.0] * 10 + [5.0 + key for key in keys]}),
        tmp_path / "input.parquet",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("NAUTILUS_BENCH_DIR", str(tmp_path / "bench"))
    yield tmp_path
    sys.modules.pop("jobs", None)


def test_examples_lists_pipelines() -> None:
    result = runner.invoke(app, ["examples"])
    assert result.exit_code == 0
    assert all(name in result.stdout for name in EXAMPLES)


@pytest.mark.usefixtures("pipelines")
def test_run_takes_the_name_of_a_built_in_pipeline() -> None:
    result = runner.invoke(app, ["run", "readings"])
    assert result.exit_code == 0, result.output
    assert "output (first 3 of 3 rows)" in _norm(result.stdout)


@pytest.mark.usefixtures("pipelines")
def test_run_shows_summary_and_output() -> None:
    result = runner.invoke(app, ["run", "jobs:totals", "--head", "3"])
    assert result.exit_code == 0, result.output
    assert "output (first 3 of 10 rows)" in _norm(result.stdout)
    assert "rows in" in result.stdout
    assert "operator" in result.stdout


@pytest.mark.usefixtures("pipelines")
def test_run_without_a_preview() -> None:
    result = runner.invoke(app, ["run", "jobs:totals", "--head", "0", "--show", "none"])
    assert result.exit_code == 0, result.output
    assert result.output == ""


def test_run_writes_the_outputs_and_previews_the_file(pipelines: pathlib.Path) -> None:
    result = runner.invoke(app, ["run", "jobs:write", "--head", "2"])
    assert result.exit_code == 0, result.output
    assert "totals.parquet (first 2 of 10 rows)" in _norm(result.stdout)
    written = pq.read_table(pipelines / "totals.parquet").sort_by("key")
    assert written["total"].to_pylist() == [10.0 + key for key in range(10)]

    again = runner.invoke(app, ["run", "jobs:write"])
    assert again.exit_code == 1
    assert "exists already" in again.stderr
    assert runner.invoke(app, ["run", "jobs:one_output"]).exit_code == 0


def test_run_says_that_a_zarr_group_has_no_rows(pipelines: pathlib.Path) -> None:
    import numpy as np
    import zarr

    group = zarr.open_group(pipelines / "cells.zarr", mode="w")
    group.create_array(
        "value",
        data=np.ones((2, 4, 4), "float32"),
        chunks=(1, 4, 4),
        dimension_names=("time", "y", "x"),
    )
    result = runner.invoke(app, ["run", "jobs:cells"])
    assert result.exit_code == 0, result.output
    assert "no output rows to preview — means.zarr holds arrays" in result.stdout


@pytest.mark.usefixtures("pipelines")
def test_run_says_that_the_result_is_empty() -> None:
    result = runner.invoke(app, ["run", "jobs:nothing_left"])
    assert result.exit_code == 0, result.output
    assert "no output rows to preview — an empty result" in result.stdout


def test_run_show_json_stdout_is_pure_json_and_save_writes_it(pipelines: pathlib.Path) -> None:
    out = pipelines / "report.json"
    result = runner.invoke(app, ["run", "jobs:totals", "--show", "json", "--save", str(out)])
    assert result.exit_code == 0, result.output
    printed = json.loads(result.stdout)  # the preview and the status went to stderr
    assert "output (first 5 of 10 rows)" in _norm(result.stderr) and "wrote" in result.stderr
    assert printed == json.loads(out.read_text())
    assert printed["summary"]["total_rows_in"] == 20
    assert printed["nautilus_version"] == nautilus.__version__


@pytest.mark.usefixtures("pipelines")
def test_run_show_markdown() -> None:
    result = runner.invoke(app, ["run", "jobs:totals", "--show", "markdown"])
    assert result.exit_code == 0, result.output
    assert "summary" in result.stdout and "nautilus run" in result.stdout


@pytest.mark.usefixtures("pipelines")
@pytest.mark.parametrize("tier", ["off", "counters", "events", "full"])
def test_run_with_every_tier_threads_and_memory(tier: str) -> None:
    options = ["--telemetry", tier, "--threads", "2", "--memory", "2GB"]
    result = runner.invoke(app, ["run", "jobs:totals", *options])
    assert result.exit_code == 0, result.output
    assert f"telemetry tier '{tier}'" in result.stdout


@pytest.mark.usefixtures("pipelines")
@pytest.mark.parametrize(
    ("place", "message"),
    [
        ("/no/such/folder", "spill: /no/such/folder is no folder"),
        ("s3://bucket/spill", "spill: s3://bucket/spill: only a local folder can be used"),
    ],
)
def test_run_hands_on_where_to_spill(place: str, message: str) -> None:
    result = runner.invoke(app, ["run", "jobs:totals", "--spill", place])
    assert result.exit_code == 1
    assert message in _norm(result.stderr)


@pytest.mark.usefixtures("pipelines")
@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ("does-not-exist", "or 'module:function'"),
        ("absent_module:job", "No module named 'absent_module'"),
        ("jobs:absent", "has no attribute 'absent'"),
        ("jobs:number", "number must return a Dataset"),
        ("jobs:verb_refuses", "filter: expected an expression"),
    ],
)
@pytest.mark.parametrize("command", [["run"], ["explain"], ["task", "make it faster", "--on"]])
def test_a_pipeline_that_does_not_load_exits_2(command: list[str], spec: str, message: str) -> None:
    result = runner.invoke(app, [*command, spec])
    assert result.exit_code == 2
    assert result.stdout == ""
    assert f"could not load pipeline '{spec}'" in result.stderr and message in result.stderr


@pytest.mark.usefixtures("pipelines")
@pytest.mark.parametrize(
    ("command", "message"),
    [
        (["run", "jobs:wrong_name"], "group_by: there is no column [key]"),
        (["run", "jobs:no_file"], "read_parquet: "),
        (["run", "jobs:totals", "--memory", "1MB"], "the limit is 1.0 MB"),
        (["explain", "jobs:wrong_name"], "group_by: there is no column [key]"),
        (["task", "make it faster", "--on", "jobs:no_file"], "read_parquet: "),
        (["run", "jobs:totals", "--daemons", " , "], "daemons roster is empty"),
        (["explain", "jobs:totals", "--daemons", " , "], "daemons roster is empty"),
    ],
)
def test_what_the_engine_refuses_exits_1_with_its_message(command: list[str], message: str) -> None:
    result = runner.invoke(app, command)
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)  # and not the error, which would be a traceback
    assert result.stdout == ""
    assert "could not run pipeline 'jobs:" in result.stderr and message in result.stderr


def test_a_run_that_fails_exits_1_with_the_message_of_the_engine(pipelines: pathlib.Path) -> None:
    damaged = bytearray((pipelines / "input.parquet").read_bytes())
    damaged[4:60] = bytes(
        56
    )  # the first column's data; the footer stays whole, so the plan is accepted
    (pipelines / "input.parquet").write_bytes(damaged)
    result = runner.invoke(app, ["run", "jobs:write", "--save", "failed.json"])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "could not run pipeline 'jobs:write'" in result.stderr
    assert "input.parquet" in result.stderr
    assert not (pipelines / "totals.parquet").exists()
    # The report is saved all the same, with what the errors panel of `nautilus serve` shows.
    assert "wrote failed.json" in _norm(result.stderr)
    report = json.loads((pipelines / "failed.json").read_text())
    assert report["status"] == "failed" and len(report["errors"]) == 1


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--show", "bogus"], "show must be one of: summary, markdown, json, none"),
        (["--telemetry", "bogus"], "telemetry must be one of: off, counters, events, full"),
        (["--memory", "2 bogus"], "memory must be bytes or text such as '2GB' or '512MiB'"),
        (["--save", "absent/report.json"], "there is no directory absent"),
        (["--threads", "0"], "Invalid value for '--threads'"),
        (["--daemons", "worker-0"], "expected HOST:PORT, got 'worker-0'"),
        (["--daemons", "worker-0:9000,worker-1:http"], "invalid port in 'worker-1:http'"),
    ],
)
def test_a_wrong_option_exits_2_before_anything_runs(
    pipelines: pathlib.Path, options: list[str], message: str
) -> None:
    result = runner.invoke(app, ["run", "jobs:leaves_a_mark", *options])
    assert result.exit_code == 2
    assert message in _norm(result.output)
    assert not (pipelines / "mark").exists()


def test_memory_takes_bytes_and_sizes() -> None:
    assert _memory(None) is None
    assert _memory("2000000000") == 2_000_000_000
    assert _memory("512MiB") == 512 * 2**20


def test_tier_is_case_insensitive() -> None:
    assert _tier("FULL") is Tier.FULL
    assert _tier("full") is Tier.FULL
    assert _tier("CoUnTeRs") is Tier.COUNTERS


def test_tier_unknown_lists_the_valid_tiers() -> None:
    with pytest.raises(
        typer.BadParameter, match=r"telemetry must be one of: off, counters, events, full"
    ):
        _tier("bogus")


def test_explain_prints_the_plan_and_runs_nothing(pipelines: pathlib.Path) -> None:
    sys.path.insert(0, str(pipelines))
    import jobs  # type: ignore[import-not-found]

    result = runner.invoke(app, ["explain", "jobs:write", "--threads", "2", "--memory", "2GB"])
    assert result.exit_code == 0, result.output

    def decided(text: str) -> list[str]:
        """Without the memory that the process holds, which is measured each time, and the total that has it."""
        measured = ("memory at least", "  process ")
        return [line for line in text.strip().splitlines() if not line.startswith(measured)]

    expected = nautilus.explain(jobs.write(), threads=2, memory="2GB")
    assert decided(result.stdout) == decided(expected)
    assert not (pipelines / "totals.parquet").exists()
    assert runner.invoke(app, ["explain", "jobs:totals"]).exit_code == 0


@pytest.mark.usefixtures("pipelines")
def test_task_prompt_includes_task_telemetry_and_definitions() -> None:
    result = runner.invoke(app, ["task", "make the totals faster", "--on", "jobs:totals"])
    assert result.exit_code == 0, result.output
    assert "make the totals faster" in result.stdout
    assert "Telemetry from the latest run" in result.stdout
    # the prompt (printed plain, not via Rich) carries full, untruncated metric definitions
    assert METRIC_SPECS["operator.process_micros"].meaning in result.stdout
    assert "Where to look" in result.stdout


def test_task_without_pipeline_omits_telemetry() -> None:
    result = runner.invoke(app, ["task", "add a feature"])
    assert result.exit_code == 0
    assert "add a feature" in result.stdout
    assert "Telemetry from the latest run" not in result.stdout


def test_task_names_files_that_exist() -> None:
    result = runner.invoke(app, ["task", "add a feature"])
    named = re.findall(r"^- `(.+?)`", result.stdout, re.M)
    assert named and all((ROOT / path).exists() for path in named)


def test_task_can_write_prompt_to_file(pipelines: pathlib.Path) -> None:
    out = pipelines / "prompt.md"
    result = runner.invoke(app, ["task", "optimize", "--on", "jobs:totals", "--save", str(out)])
    assert result.exit_code == 0, result.output
    assert "optimize" in out.read_text()


SMALL = ["--rows", "2000", "--batch", "500", "--keys", "10", "--trials", "2", "--warmup", "0"]


def test_bench_measures_records_and_compares(pipelines: pathlib.Path) -> None:
    baseline = ["--baseline", "baselines/b.json"]
    first = runner.invoke(app, ["bench", "bench-keyed", *SMALL, *baseline, "--json", "--update"])
    assert first.exit_code == 0, first.output
    result = json.loads(first.stdout)  # what was updated went to stderr
    assert (result["rows_in"], result["rows_out"], result["deterministic"]) == (2000, 10, True)
    assert "updated baseline" in first.stderr
    assert list(load_baseline(pipelines / "baselines/b.json")) == ["bench-keyed"]

    second = runner.invoke(app, ["bench", "bench-keyed", *SMALL, *baseline])
    assert second.exit_code == 0, second.output
    assert "rows/s (median)" in second.stdout and "vs baseline:" in second.stdout
    changed = runner.invoke(app, ["bench", "bench-keyed", *SMALL[2:], "--rows", "1000", *baseline])
    assert "OUTPUT-CHANGED" in changed.stdout


def test_bench_runs_a_pipeline_that_writes_files(pipelines: pathlib.Path) -> None:
    result = runner.invoke(app, ["bench", "jobs:write", "--trials", "2", "--warmup", "0"])
    assert result.exit_code == 0, result.output
    assert not (pipelines / "totals.parquet").exists()


@pytest.mark.usefixtures("pipelines")
def test_bench_says_what_went_wrong() -> None:
    absent = runner.invoke(app, ["bench", "does-not-exist"])
    assert absent.exit_code == 2 and "could not load pipeline" in absent.stderr
    refused = runner.invoke(app, ["bench", "jobs:wrong_name"])
    assert refused.exit_code == 1 and "could not run pipeline" in refused.stderr
    off = runner.invoke(app, ["bench", "jobs:totals", "--telemetry", "off"])
    assert off.exit_code == 2 and "bench needs telemetry >= counters" in _norm(off.output)


def test_bench_check_passes_an_unchanged_output_and_fails_a_changed_one(
    pipelines: pathlib.Path,
) -> None:
    # The threshold is one that no noise reaches, because this is not a test of speed.
    check = ["bench-check", "--threshold", "1000"]
    recorded = runner.invoke(app, ["bench", "jobs:totals", *SMALL, "--update"])
    assert recorded.exit_code == 0, recorded.output
    passed = runner.invoke(app, check)
    assert passed.exit_code == 0, passed.output
    assert "no regressions" in passed.stdout

    table = pq.read_table(pipelines / "input.parquet")
    more = table.set_column(1, "value", pa.array([7.0] * table.num_rows))
    pq.write_table(more, pipelines / "input.parquet")
    failed = runner.invoke(app, check)
    assert failed.exit_code == 1
    assert "OUTPUT-CHANGED" in failed.stdout and "1 failure(s): jobs:totals" in _norm(failed.stdout)
    assert runner.invoke(app, [*check, "--update"]).exit_code == 0
    assert runner.invoke(app, check).exit_code == 0


def test_bench_check_needs_a_baseline_and_can_record_the_first(
    pipelines: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = runner.invoke(app, ["bench-check"])
    assert missing.exit_code == 2 and "no baseline at" in missing.stdout

    for name in [name for name in EXAMPLES if name.startswith("bench-") and name != "bench-keyed"]:
        monkeypatch.delitem(EXAMPLES, name)
    for name, small in (("ROWS", 2000), ("BATCH", 500), ("KEYS", 10)):
        monkeypatch.setattr(f"nautilus.cli.DEFAULT_{name}", small)
    first = runner.invoke(app, ["bench-check", "--update"])
    assert first.exit_code == 0, first.output
    assert list(load_baseline(pipelines / "benchmarks/baseline.json")) == ["bench-keyed"]

    (pipelines / "old.json").write_text('{"version": 1, "results": {}}')
    old = runner.invoke(app, ["bench-check", "--baseline", "old.json"])
    assert old.exit_code == 2 and "delete it and record a new one" in _norm(old.stderr)


@pytest.fixture
def no_browser(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The addresses that would have been opened."""
    opened: list[str] = []
    monkeypatch.setattr(live, "open_in_browser", opened.append)
    monkeypatch.delenv("NAUTILUS_DASHBOARD_TOKEN", raising=False)
    return opened


@pytest.mark.usefixtures("pipelines")
def test_dashboard_serves_and_exits(no_browser: list[str]) -> None:
    command = ["dashboard", "jobs:totals", "--no-linger", "--port", "0"]
    result = runner.invoke(app, command)
    assert result.exit_code == 0, result.output
    assert "live dashboard at http://127.0.0.1:" in _norm(result.stdout)
    assert no_browser == []
    limits = ["--threads", "2", "--memory", "2GB", "--telemetry", "full"]
    assert runner.invoke(app, [*command, *limits, "--open"]).exit_code == 0
    assert len(no_browser) == 1


@pytest.mark.usefixtures("pipelines", "no_browser")
@pytest.mark.parametrize("stays", [["--no-linger"], ["--max-seconds", "1"]])
def test_dashboard_tells_a_failed_run_once(stays: list[str]) -> None:
    # OSError: the run cannot read a file, which is not the port that cannot be bound.
    result = runner.invoke(app, ["dashboard", "jobs:no_file", "--port", "0", *stays])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert result.stderr.count("could not run pipeline 'jobs:no_file'") == 1
    assert "could not bind" not in result.output
    assert ("the dashboard stays up at" in result.stderr) == ("--max-seconds" in stays)


@pytest.mark.usefixtures("no_browser")
@pytest.mark.parametrize(
    "command", [["dashboard", "jobs:totals"], ["serve", "--report", "report.json"]]
)
def test_a_port_that_is_taken_and_a_host_without_a_token(
    pipelines: pathlib.Path, command: list[str]
) -> None:
    (pipelines / "report.json").write_text("{}")
    with socket.create_server(("127.0.0.1", 0)) as taken:
        port = str(taken.getsockname()[1])
        busy = runner.invoke(app, [*command, "--port", port])
    assert busy.exit_code == 1 and f"could not bind 127.0.0.1:{port}" in busy.stderr
    exposed = runner.invoke(app, [*command, "--port", "0", "--host", "0.0.0.0"])
    assert exposed.exit_code == 2 and "NAUTILUS_DASHBOARD_TOKEN" in exposed.stderr


@pytest.mark.usefixtures("no_browser")
def test_dashboard_and_serve_say_what_they_cannot_read(pipelines: pathlib.Path) -> None:
    unknown = runner.invoke(app, ["dashboard", "does-not-exist"])
    assert unknown.exit_code == 2 and "could not load pipeline" in unknown.stderr
    (pipelines / "text.json").write_text("no report")
    for name in ("absent.json", "text.json"):
        result = runner.invoke(app, ["serve", "--report", name])
        assert result.exit_code == 1 and "could not read a report from" in result.stderr


def test_host_and_port_are_split_at_the_last_colon() -> None:
    assert _split_host_port("worker-0:9000") == ("worker-0", 9000)
    assert _split_host_port("127.0.0.1:0") == ("127.0.0.1", 0)
    for value in ("worker-0", ":9000", ""):
        with pytest.raises(typer.BadParameter) as refused:
            _split_host_port(value)
        assert refused.value.message == f"expected HOST:PORT, got {value!r}"
    for value in ("worker-0:", "worker-0:http", "worker-0:65536", "worker-0:-1", "worker-0: 80"):
        with pytest.raises(typer.BadParameter) as refused:
            _split_host_port(value)
        assert refused.value.message == f"invalid port in {value!r}"


def test_daemons_come_from_the_option_or_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NAUTILUS_DAEMONS", raising=False)
    assert _parse_daemons(None) is None and _parse_daemons("") is None
    both = [("worker-0", 9000), ("worker-1", 9001)]
    assert _parse_daemons("worker-0:9000, worker-1:9001,") == both
    monkeypatch.setenv("NAUTILUS_DAEMONS", "worker-2:9002")
    assert _parse_daemons(None) == [("worker-2", 9002)]
    assert _parse_daemons("worker-0:9000") == [("worker-0", 9000)]
    # Nothing between the commas is a roster without daemons, which the run refuses.
    assert _parse_daemons(" , ") == []


@pytest.mark.usefixtures("pipelines", "no_browser")
@pytest.mark.parametrize(
    "command", [["run"], ["explain"], ["dashboard", "--port", "0", "--no-linger"]]
)
def test_settings_of_a_cluster_that_cannot_be_used(
    command: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Nothing is dialled: the settings are read first.
    daemons = ["jobs:totals", "--daemons", "127.0.0.1:9"]
    monkeypatch.setenv("NAUTILUS_CLUSTER_SECRET", "short")
    secret = runner.invoke(app, [*command, *daemons])
    assert secret.exit_code == 2
    assert "cluster secret is 5 bytes; use at least 16" in secret.stderr
    assert "could not run pipeline" not in secret.stderr
    monkeypatch.delenv("NAUTILUS_CLUSTER_SECRET")
    monkeypatch.setenv("NAUTILUS_CLUSTER_TLS_CERT", "node.crt")
    files = runner.invoke(app, [*command, *daemons])
    assert files.exit_code == 1
    assert "could not run pipeline 'jobs:totals': TLS is half-configured" in files.stderr


@pytest.mark.usefixtures("no_browser")
def test_the_commands_divide_a_run_among_daemons(pipelines: pathlib.Path) -> None:
    nodes = ["local", "worker-0@127.0.0.1", "worker-1@127.0.0.1"]
    # In the working folder, where the daemons find `input.parquet` under the name that `jobs.py` gives it.
    with Daemons(pipelines / "logs", cwd=pipelines) as started:
        roster = ",".join(f"{host}:{port}" for host, port in started.roster)
        result = runner.invoke(app, ["run", "jobs:write", "--daemons", roster, "--show", "json"])
        assert result.exit_code == 0, result.output
        report = json.loads(result.stdout)
        assert list(dict.fromkeys(row["node"] for row in report["operators"])) == nodes
        written = pq.read_table(pipelines / "totals.parquet").sort_by("key")
        assert written["total"].to_pylist() == [10.0 + key for key in range(10)]

        summary = runner.invoke(app, ["run", "jobs:totals"], env={"NAUTILUS_DAEMONS": roster})
        assert summary.exit_code == 0, summary.output
        assert "output (first 5 of 10 rows)" in _norm(summary.stdout)
        # The limit of the summary is the sum of the limits of the three processes.
        assert "in one process, limit" in _norm(summary.stdout)
        assert "for all 3" in _norm(summary.stdout)

        dashboard = ["dashboard", "jobs:totals", "--no-linger", "--port", "0"]
        shown = runner.invoke(app, [*dashboard, "--daemons", roster])
        assert shown.exit_code == 0, shown.output
        assert "running 'jobs:totals' (across 2 daemons) · press Ctrl-C" in _norm(shown.stdout)

        # Last, because a daemon that was only asked is free a moment after the command has ended, and not before.
        explained = runner.invoke(app, ["explain", "jobs:totals", "--daemons", roster])
        assert explained.exit_code == 0, explained.output
        assert "run on 3 processes" in explained.stdout and nodes[2] in explained.stdout
    alone = runner.invoke(app, dashboard)
    assert alone.exit_code == 0, alone.output
    assert "running 'jobs:totals' · press Ctrl-C to stop" in _norm(alone.stdout)


@pytest.mark.usefixtures("no_settings")
def test_worker_must_be_told_which_host_to_advertise(served: list[Any]) -> None:
    result = runner.invoke(app, ["worker"])
    assert result.exit_code == 2
    assert "--advertise is required (or set $NAUTILUS_ADVERTISE_HOST)" in _norm(result.stderr)
    assert served == []


@pytest.mark.usefixtures("no_settings")
def test_worker_refuses_what_is_unsafe_before_it_listens(
    served: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = ["worker", "--advertise", "worker-0"]
    refused = "refusing to bind '0.0.0.0' (a non-loopback interface) without a cluster secret"
    # Without options a daemon listens for every machine, on both of its ports.
    for options in ([], ["--listen", "127.0.0.1:0"], ["--bind", "127.0.0.1"]):
        exposed = runner.invoke(app, [*worker, *options])
        assert exposed.exit_code == 2 and refused in _norm(exposed.stderr)
    local = ["--listen", "127.0.0.1:0", "--bind", "127.0.0.1"]
    nowhere = runner.invoke(app, ["worker", "--advertise", "0.0.0.0", *local])
    assert nowhere.exit_code == 2
    assert "worker advertised non-routable host '0.0.0.0'" in _norm(nowhere.stderr)
    monkeypatch.setenv("NAUTILUS_CLUSTER_TLS_KEY", "node.key")
    half = runner.invoke(app, [*worker, *local])
    assert half.exit_code == 2 and "TLS is half-configured" in _norm(half.stderr)
    assert served == []


@pytest.mark.usefixtures("no_settings")
@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--listen", "9000"], "expected HOST:PORT, got '9000'"),
        (["--listen", "127.0.0.1:http"], "invalid port in '127.0.0.1:http'"),
        (["--memory", "2 bogus"], "memory must be bytes or text such as '2GB' or '512MiB'"),
        (["--cache", "2 bogus"], "cache must be bytes or text such as '2GB' or '512MiB'"),
        (["--threads", "0"], "Invalid value for '--threads'"),
        (["--healthcheck", "worker-0"], "expected HOST:PORT, got 'worker-0'"),
    ],
)
def test_a_wrong_option_of_worker_exits_2(
    served: list[Any], options: list[str], message: str
) -> None:
    result = runner.invoke(app, ["worker", "--advertise", "worker-0", *options])
    assert result.exit_code == 2
    assert message in _norm(result.output)
    assert served == []


@pytest.mark.usefixtures("no_settings")
def test_worker_serves_with_its_options_and_prints_where_it_listens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[Any, ...]] = []

    def serve(*given: Any, sample: Any, on_bound: Any) -> None:
        """What the engine does up to its first run, on a port that it chose."""
        calls.append(given)
        on_bound(4711)

    monkeypatch.setattr(_native, "serve", serve)
    monkeypatch.setenv("NAUTILUS_ADVERTISE_HOST", "worker-7")
    local = ["worker", "--listen", "127.0.0.1:0", "--bind", "127.0.0.1"]
    limits = ["--threads", "3", "--memory", "1GB", "--cache", "250MB", "--spill", "/scratch"]
    result = runner.invoke(app, [*local, *limits])
    assert result.exit_code == 0, result.output
    assert result.stdout == "listening on 127.0.0.1:4711\n"
    # The option comes before the environment.
    assert runner.invoke(app, [*local, "--advertise", "worker-8"]).exit_code == 0
    assert calls == [
        ("127.0.0.1", 0, "127.0.0.1", "worker-7", 3, 10**9, 250 * 10**6, "/scratch", None, None),
        ("127.0.0.1", 0, "127.0.0.1", "worker-8", None, None, None, None, None, None),
    ]

    def taken(*given: Any, **named: Any) -> None:
        raise OSError("Address already in use")

    monkeypatch.setattr(_native, "serve", taken)
    failed = runner.invoke(app, local)
    assert failed.exit_code == 1
    assert "could not serve on 127.0.0.1:0: Address already in use" in _norm(failed.stderr)


def test_worker_healthcheck_says_whether_a_daemon_listens() -> None:
    # It needs no host to advertise and no secret, because it only connects.
    with socket.create_server(("127.0.0.1", 0)) as listening:
        address = f"127.0.0.1:{listening.getsockname()[1]}"
        assert runner.invoke(app, ["worker", "--healthcheck", address]).exit_code == 0
    assert runner.invoke(app, ["worker", "--healthcheck", address]).exit_code == 1


def test_catalog_lists_every_metric() -> None:
    result = runner.invoke(app, ["catalog"])
    assert result.exit_code == 0
    assert all(name in result.stdout for name in METRIC_SPECS)


def test_catalog_markdown_lists_every_metric() -> None:
    result = runner.invoke(app, ["catalog", "--md"])
    assert result.exit_code == 0
    assert "operator.process_micros" in result.stdout
    assert "Nautilus telemetry reference" in result.stdout


def test_reference_prints_the_page() -> None:
    result = runner.invoke(app, ["reference"])
    assert result.exit_code == 0
    assert result.stdout.strip() == (ROOT / "docs/telemetry-reference.md").read_text().strip()


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert nautilus.__version__ in result.stdout
    # The number is written once, in pyproject.toml.
    assert f'\nversion = "{nautilus.__version__}"\n' in (ROOT / "pyproject.toml").read_text()


@pytest.mark.usefixtures("pipelines")
@pytest.mark.parametrize(
    "program",
    [[str(pathlib.Path(sys.executable).parent / "nautilus")], [sys.executable, "-m", "nautilus"]],
)
def test_the_installed_program_finds_a_module_in_the_working_folder(program: list[str]) -> None:
    done = subprocess.run([*program, "run", "jobs:totals"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "first 5 of 10 rows" in _norm(done.stdout)


def test_importing_nautilus_does_not_import_the_command() -> None:
    code = "import sys, nautilus; print({'typer', 'rich', 'nautilus.cli'} & set(sys.modules))"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "set()"


#: The defaults that the reference page says in words.
_BY_MACHINE = (
    "the system's folder for temporary files",
    "one per core",
    "half of the machine's memory",
    "an eighth of the memory limit",
)


def test_the_reference_page_lists_the_commands_and_options_of_the_program() -> None:
    page = (ROOT / "docs/cli-reference.md").read_text()
    program = typer.main.get_command(app)
    assert isinstance(program, TyperGroup)
    commands = page.split("## Commands")[1].split("\n## ")[0].split("\n### ")[1:]
    listed = {}
    for text in commands:
        rows = re.findall(r"^\| `([\w-]+).*?` \| (.+?) \|", text, re.M)
        listed[text.split("\n")[0]] = {name: default.strip("`") for name, default in rows}
    found = {}
    for name, command in program.commands.items():
        found[name] = options = {}
        for parameter in command.params:
            default = {None: "none", False: "false"}.get(parameter.default, str(parameter.default))
            if isinstance(parameter, TyperArgument):
                options[parameter.name.upper()] = "required"
            elif parameter.required:
                options[parameter.opts[0]] = "required"
            elif parameter.secondary_opts:
                # The page names the one of the two that holds if neither is given.
                named = parameter.opts if parameter.default else parameter.secondary_opts
                options[parameter.opts[0]] = named[0]
            else:
                options[parameter.opts[0]] = default
    assert (listed["bench"].pop("--label"), found["bench"].pop("--label")) == ("the pipeline", "")
    # A default that depends on the machine is said in words.
    for options in listed.values():
        for option in {"--threads", "--memory", "--cache", "--spill"} & set(options):
            assert options.pop(option) in _BY_MACHINE
    for options in found.values():
        for option in {"--threads", "--memory", "--cache", "--spill"} & set(options):
            assert options.pop(option) == "none"
    assert listed == found
