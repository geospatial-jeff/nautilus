"""The CLI: humans run pipelines and read telemetry; `task` prints an agent-ready prompt.

The commands run on ``jobs.py``, a module that the fixture ``pipelines`` writes into the working folder, as a user would.
The exact exit codes and the ``BadParameter`` messages are part of what is tested.
"""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
from collections.abc import Iterator

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import typer
from typer.core import TyperArgument, TyperGroup
from typer.testing import CliRunner

import nautilus
from nautilus.cli import _memory, _tier, app
from nautilus.telemetry import METRIC_SPECS, Tier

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
    """The working folder, with ``jobs.py`` and a small input: ten keys whose totals are 10 to 19."""
    (tmp_path / "jobs.py").write_text(JOBS)
    keys = list(range(10))
    pq.write_table(
        pa.table({"key": keys * 2, "value": [5.0] * 10 + [5.0 + key for key in keys]}),
        tmp_path / "input.parquet",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    yield tmp_path
    sys.modules.pop("jobs", None)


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
    ("spec", "message"),
    [
        ("does-not-exist", "use 'module:function'"),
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
    result = runner.invoke(app, ["run", "jobs:write"])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "could not run pipeline 'jobs:write'" in result.stderr
    assert "input.parquet" in result.stderr
    assert not (pipelines / "totals.parquet").exists()


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--show", "bogus"], "show must be one of: summary, markdown, json, none"),
        (["--telemetry", "bogus"], "telemetry must be one of: off, counters, events, full"),
        (["--memory", "2 bogus"], "memory must be bytes or text such as '2GB' or '512MiB'"),
        (["--save", "absent/report.json"], "there is no directory absent"),
        (["--threads", "0"], "Invalid value for '--threads'"),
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
    assert result.stdout.strip() == nautilus.explain(jobs.write(), threads=2, memory="2GB").strip()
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
            else:
                options[parameter.opts[0]] = default
    # A default that depends on the machine is said in words.
    for options in listed.values():
        for option in {"--threads", "--memory"} & set(options):
            assert options.pop(option) in ("one per core", "half of the machine's memory")
    for options in found.values():
        for option in {"--threads", "--memory"} & set(options):
            assert options.pop(option) == "none"
    assert listed == found
