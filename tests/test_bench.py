"""The benchmark harness: robust statistics, noise-aware comparison, measurement, and baseline I/O."""

import json
import pathlib
from typing import Any

import pytest

from nautilus import bench
from nautilus.bench import BenchResult, Environment, Stats
from nautilus.telemetry import Tier
from nautilus.testing import batch, value_digest

ENVIRONMENT = Environment("0.0.1", "3.14", "test", "cpu", None)  # fixed: no git subprocess


@pytest.fixture(autouse=True)
def inputs(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NAUTILUS_BENCH_DIR", str(tmp_path / "bench"))


def test_summarize_uses_median_and_iqr() -> None:
    s = bench.summarize([300, 100, 500, 200, 400])  # unsorted on purpose
    assert s.median == 300
    assert s.iqr == 200  # inclusive quartiles of 1..5 hundreds: q1=200, q3=400
    assert s.rel_spread == pytest.approx(200 / 300)
    assert (s.min, s.max) == (100, 500)


def test_summarize_single_sample_has_zero_spread() -> None:
    s = bench.summarize([1234.0])
    assert s.median == 1234 and s.iqr == 0 and s.rel_spread == 0


def _result(
    median: float,
    *,
    spread: float = 0.02,
    value: float = 1.0,
    platform: str = "linux",
    processor: str = "cpu",
    **changed: Any,
) -> BenchResult:
    stats = Stats((median,), median, median * spread, spread, median, median)
    env = Environment("0.0.1", "3.14", platform, processor, "abc1234")
    scale = {"rows": 1, "batch": 1, "keys": 1, "threads": None, "memory": None, "tier": 1}
    digests = (value_digest([batch(k=[1], v=[value])]),)
    fields: dict[str, Any] = {"rows_in": 1, "rows_out": 1, "deterministic": True} | changed
    return BenchResult(
        "p", scale, 1, stats, value_digests=digests, environment=env, recorded_at="", **fields
    )


def test_compare_flags_a_regression_beyond_the_noise() -> None:
    c = bench.compare(_result(1000), _result(800))  # -20%, noise 2% -> threshold 7%
    assert c.status == "REGRESSED" and c.delta == pytest.approx(-0.2)
    assert bench.is_failure(c.status)


def test_compare_flags_an_improvement() -> None:
    c = bench.compare(_result(1000), _result(1200))
    assert c.status == "IMPROVED" and not bench.is_failure(c.status)


def test_compare_calls_a_small_change_unchanged() -> None:
    c = bench.compare(_result(1000), _result(1030))  # +3% < 7% floor
    assert c.status == "unchanged"


def test_compare_refuses_a_win_below_twice_the_noise() -> None:
    # +15% looks like a win, but with 10% run-to-run noise the bar is 2x10% = 20%, so it does not count.
    c = bench.compare(_result(1000, spread=0.10), _result(1150, spread=0.10))
    assert c.threshold == pytest.approx(0.20)
    assert c.status == "unchanged"


@pytest.mark.parametrize("changed", [{"value": 1.001}, {"rows_in": 2}, {"rows_out": 2}])
def test_compare_output_change_always_fails_even_on_a_speedup(changed: dict[str, Any]) -> None:
    c = bench.compare(_result(1000), _result(2000, **changed))
    assert c.status == "OUTPUT-CHANGED" and bench.is_failure(c.status)


def test_compare_allows_the_rounding_of_another_order_of_addition() -> None:
    c = bench.compare(_result(1000), _result(1000, value=1.0 + 2**-52))
    assert c.status == "unchanged"


def test_compare_does_not_judge_an_output_that_is_not_the_same_in_every_trial() -> None:
    c = bench.compare(_result(1000), _result(1000, value=2.0, deterministic=False))
    assert c.status == "nondeterministic" and not bench.is_failure(c.status)


@pytest.mark.parametrize(
    ("here", "there"),
    [
        ({"platform": "linux"}, {"platform": "darwin"}),
        # The same image of the operating system on another CPU.
        ({"processor": "Xeon-8370C"}, {"processor": "EPYC-7763"}),
    ],
)
def test_compare_does_not_judge_perf_across_machines_but_still_checks_output(
    here: dict[str, str], there: dict[str, str]
) -> None:
    same_output = bench.compare(_result(1000, **here), _result(500, **there))
    assert same_output.status == "machine-differs" and not bench.is_failure(same_output.status)
    changed_output = bench.compare(_result(1000, **here), _result(1000, value=2.0, **there))
    assert changed_output.status == "OUTPUT-CHANGED"  # correctness is machine-independent


def test_compare_is_symmetric_about_the_threshold_definition() -> None:
    # the bar is max(floor, 2*noise) using the larger of the two runs' noise
    c = bench.compare(_result(1000, spread=0.01), _result(900, spread=0.30))
    assert c.threshold == pytest.approx(0.60) and c.status == "unchanged"  # -10% < 60% bar


def test_threshold_for_widens_only_a_known_noisy_benchmark(monkeypatch: pytest.MonkeyPatch) -> None:
    # A benchmark listed in PER_BENCHMARK_FLOOR gets a wider floor; every other keeps the caller's; the
    # floor only ever widens, never narrows.
    monkeypatch.setitem(bench.PER_BENCHMARK_FLOOR, "noisy", 0.15)
    assert bench.threshold_for("noisy", 0.10) == 0.15
    assert bench.threshold_for("bench-keyed", 0.10) == 0.10
    assert bench.threshold_for("noisy", 0.99) == 0.99  # a higher caller floor is not narrowed


def test_measure_reduces_trials_to_a_stable_deterministic_result() -> None:
    r = bench.measure(
        "bench-keyed", rows=8192, batch=1024, keys=100, trials=3, environment=ENVIRONMENT
    )
    assert r.deterministic and (r.rows_in, r.rows_out) == (8192, 100)
    assert r.throughput_rows_per_sec.median > 0
    assert len(r.throughput_rows_per_sec.samples) == 3
    again = bench.measure_like(r, trials=1, threads=1, environment=ENVIRONMENT)
    assert again.value_digests == r.value_digests
    assert again.scale == r.scale | {"threads": 1}


def test_measure_requires_telemetry_for_the_row_counts() -> None:
    with pytest.raises(ValueError, match="tier"):
        bench.measure("readings", trials=2, tier=Tier.OFF)


def test_baseline_round_trips_through_json(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "new" / "baseline.json"
    original = {"p": _result(12345.0)}
    bench.save_baseline(path, original)
    # frozen dataclasses compare by value; samples survive the JSON tuple/list
    assert bench.load_baseline(path) == original
    assert bench.load_baseline(path)["p"].value_digests[0].float_sums


def test_a_baseline_of_the_python_engine_is_refused(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps({"version": 1, "results": {}}))
    with pytest.raises(ValueError, match="has version 1 and not 2"):
        bench.load_baseline(path)
