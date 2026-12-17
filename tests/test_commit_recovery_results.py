"""The reducer must reopen cuts and distinguish erasure from confirmed reversal."""

from contextlib import closing
import json
import sqlite3

import pytest

from evaluation import commit_recovery_results as scores


def test_retired_reserve_receipt_loss_and_wrong_winner(tmp_path):
    rec, trial = scores.rec, scores.trial
    home = tmp_path / "fixture"
    row = rec.fixture(home, 6, 3)
    (tmp_path / "cuts").mkdir()
    schedule = ("pair", "reserve", "replacement", "bundle", 1)
    f = tmp_path / "commits"
    with f.open("x") as out:
        h = trial.episode(home, row, schedule, out)
    marks = {(m["run"], m["cut"]): m for m in scores.lines(f)}
    views = {name: rec.observe(rec.View(home, name), row) for name in rec.IMAGES}
    r = h["run"]
    inv, reports = scores.recover(tmp_path, marks.copy(), row, r, views)
    verdict = scores.contrast(row, h, inv, reports[::-1])
    assert verdict == dict(
        final="correct",
        without_close="unknown",
        endpoints="continuous",
        statements="broken",
        live_only="continuous",
        counts="continuous",
        receipt_pair="broken",
        continuity="broken",
        missing_first="unknown",
        missing_last="broken",
        missing_reserve="unknown",
        hidden_reserve="continuous",
    )
    file = tmp_path / "cuts" / (marks[r, 1]["snapshot"] + ".sqlite")
    with closing(sqlite3.connect(file)) as c, c:
        c.execute("UPDATE plan SET reserve=NULL")
    with pytest.raises(ValueError):
        scores.recover(tmp_path, marks.copy(), row, r, views)
    # A valid first snapshot cannot replace another ordinal's evidence either.
    bad = marks.copy()
    bad[r, 1] = marks[r, 1] | {"snapshot": marks[r, 2]["snapshot"]}
    with pytest.raises(ValueError):
        scores.recover(tmp_path, bad, row, r, views)


def test_legacy_table_requires_exact_prior_evidence(tmp_path):
    p = tmp_path / "trials.csv"
    p.write_text(json.dumps({"execution": "correct"}))
    with pytest.raises(ValueError):
        scores.legacy(p)
