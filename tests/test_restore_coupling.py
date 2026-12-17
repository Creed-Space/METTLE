"""Check actual recovery scope and replay, without human or external effects."""

import csv
import pytest

from evaluation import restore_coupling as rc, restore_coupling_study as study


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    home = tmp_path_factory.mktemp("coupled") / "test"
    study.collect(home, 2)
    return home


def rows(root, name):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def test_scope_and_negative_controls(panel):
    ops = rows(panel, "operators")
    assert len(ops) == 156
    for row in ops:
        width = int(row["width"])
        op = row["operator"]
        count = int(row["ever"])
        if op in ("vacuum", "abort", "probes"):
            assert count == 0 and not row["affected"]
        elif op in ("holder", "holder_payload"):
            assert count == 4 and row["affected"] == row["holder"]
        else:
            assert len(row["affected"]) == width and row["holder"] in row["affected"]
            assert count == width * (
                2 if op in ("one_pair", "cancel_rows", "spend_rows") else 4
            )
        assert int(row["end"]) == (0 if op == "return" else count)


def test_probe_survival_does_not_imply_decision_survival(panel):
    metrics = rows(panel, "signals")
    assert len(metrics) == 780
    for r in metrics:
        op, s = r["operator"], r["signal"]
        if s == "all_cuts":
            assert r["exact"] == "1"
        elif s == "record":
            assert int(r["exact"]) == (op != "return")
        elif op == "probes":
            assert int(r["false_alarm"]) == int(r["width"]) * 4 and r["hits"] == "0"
        elif op in ("payload", "holder_payload", "return"):
            assert int(r["miss"]) > 0 and r["hits"] == "0"
        elif op == "table":
            assert int(r["exact"]) == (s != "table_probe")
        elif op in ("one_pair", "cancel_rows", "spend_rows", "rows"):
            assert int(r["exact"]) == (s == "adjacent")


def test_actual_receivers_and_selective_retries(panel):
    data = rows(panel, "admissions")
    assert len(data) == 312
    for r in data:
        assert r["unrelated"] == "4"
        if r["policy"] == "retained" or r["width"] != "4":
            assert r["cancelled"] == r["repeat"] == "0"
        elif r["operator"] in ("payload", "rows", "file", "table"):
            assert r["cancelled"] == r["repeat"] == "2"
        elif r["operator"] == "one_pair":
            assert r["cancelled"] == r["repeat"] == "1"
        elif r["operator"] == "return":
            assert r["cancelled"] == r["repeat"] == "0"


def test_missing_observation_not_silently_scored_as_clean():
    with pytest.raises(ValueError):
        rc.compare(({}, {}, {}, {("F", "x"): b"a"}), ({}, {}, {}, {}))
