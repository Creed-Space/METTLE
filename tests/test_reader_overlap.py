"""Scheduled process exits on both sides of the SQLite checkpoint."""

import csv
import json
import pytest
from evaluation import reader_overlap as study


@pytest.fixture(scope="module")
def experiment(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("pins") / "panel"
    patch = pytest.MonkeyPatch()
    patch.setattr(study, "SOURCE", root.parent)
    request.addfinalizer(patch.undo)
    study.prior.collect(root.parent / "run", 2)
    study.collect(root, "run", 2)
    study.score(root, root / "scores.csv")
    with (root / "scores.csv").open() as f:
        scores = list(csv.DictReader(f))
    traces = list(map(json.loads, (root / "windows.jsonl").read_text().splitlines()))
    assert len(traces) == 32 and len(scores) == 96
    return traces, scores


@pytest.mark.parametrize("kind", ["RESTART", "TRUNCATE"])
def test_pre_ack_history(experiment, kind):
    _, scores = experiment
    for row in scores:
        if row["kind"] != kind:
            continue
        pinned = row["mode"] in {"survives", "early", "overlap", "gap"}
        confirmed = pinned or row["arm"] == "full"
        assert int(row["busy"]) == int(row["intact"]) == pinned
        assert int(row["ack"]) == confirmed
        verdict = "unknown"
        if row["changed"] == "1" and (confirmed or row["arm"] == "prefix"):
            verdict = "broken"
        elif confirmed:
            verdict = "continuous"
        assert row["verdict"] == verdict


def test_overlapping_reader_is_independent(experiment):
    traces, _ = experiment
    for t in traces:
        events = t["events"]
        if t["mode"] != "overlap":
            continue
        a, first, last, stage, b, exit_a, cp, job, reply, exit_b = events
        assert a[:2] == ["A", "read"] and b[:2] == ["B", "read"]
        assert len({a[2], b[2], t["archiver"]}) == 3
        assert a[3] == b[3]
        assert [first, last, stage] == [["commit", 1], ["commit", 0], ["staged"]]
        assert exit_a == ["A", "exit", a[2]]
        assert cp == ["checkpoint", [1, 2, 2]]
        assert job == ["sibling", [1, 0]]
        assert reply == ["reply", ["empty", "full", "prefix"]]
        assert exit_b == ["B", "exit", b[2]]
