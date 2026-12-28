"""The agent-facing surface — markdown digest (numbers ⊆ JSON) and query helpers that project but
never diagnose."""

import re

import pytest

from test_telemetry_report import report, stage


@pytest.mark.parametrize("token_budget", [300, 4000])
def test_markdown_numbers_are_a_subset_of_json(token_budget: int) -> None:
    rep = report()
    md = rep.to_markdown(token_budget=token_budget)
    js = rep.to_json()
    for token in set(re.findall(r"\d+", md)):
        assert token in js, f"number {token!r} in markdown is not present in the JSON report"


def test_markdown_has_summary_and_explicit_rankings() -> None:
    md = report().to_markdown()
    assert "## summary" in md
    assert "by self-time" in md
    assert "by io-wait" in md
    assert "to_json()" in md  # points the agent at the full data


def test_markdown_keeps_to_its_budget_and_says_what_is_missing() -> None:
    many = tuple(stage("scan", "source", at, operator__rows_in=at + 1) for at in range(500))
    rep = report(instances=many)
    md = rep.to_markdown(token_budget=1000)
    assert len(md) <= 4000 and "more operators omitted" in md
    assert "| scan | 500 |" in md, "the stages are always there"


def test_markdown_leaves_out_instances_that_handled_nothing() -> None:
    md = report(instances=(stage("scan", "source", 0, operator__rows_in=1), stage("scan", "source", 1)))  # fmt: skip
    text = md.to_markdown()
    assert "| scan | 0 |" in text and "| scan | 1 |" not in text and "| scan | 2 |" in text


def test_query_helpers_project_not_diagnose() -> None:
    rep = report()
    second = rep.operator("scan", 1)
    assert second is not None and second.subtask_index == 1
    assert rep.operator("does-not-exist") is None
    assert rep.edge("reader", "scan") is not None
    assert rep.edge("state", "scan") is None

    busy = [s.busy_micros_total for s in rep.by_self_time()]
    assert busy == sorted(busy, reverse=True)  # ranked, descending, by the stated axis
    waits = [s.io_wait_micros_total for s in rep.by_io_wait()]
    assert waits == sorted(waits, reverse=True)
