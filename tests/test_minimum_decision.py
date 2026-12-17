"""Per-holder restore tests, exclusively synthetic."""

from contextlib import closing
import csv

import pytest

from evaluation import (
    copy_guard as cg,
    minimum_decision as f,
    operation_checkpoint as cp,
)
from evaluation import minimum_decision_study as study


def test_exact_position_does_not_imply_matching_decision():
    record = (["key"], ("spent", "first"))
    tips = f.chain(record)
    assert tips[:2] == f.chain((["key"], cp.PENDING))
    for value in (("cancelled", None), ("spent", "second")):
        other = (["key"], value)
        assert f.rules(other, [(2, tips[-1], "original")]) == dict(
            number=True, digest=False, original=False
        )
        assert f.rules(other, [(1, tips[1], "original")]) == dict(
            number=True, digest=True, original=False
        )
    assert not any(f.rules(record, []).values())
    assert not any(f.rules((["key"], cp.OPEN), [(1, tips[1], "original")]).values())


def test_floor_survives_interrupted_write_and_rejects_fork(tmp_path):
    key = cg.Ed25519PrivateKey.generate()
    p = tmp_path / "f.sqlite"

    def put(value, **kw):
        return f.write(p, "F", key, {"j": (["j"], value)}, **kw)

    def get():
        with closing(cp.handle(p)) as db:
            return f.read(db, "F", key.public_key())["j"]

    put(cp.OPEN, initial=True)
    put(cp.PENDING)
    put(("spent", "receipt"), abort=True)
    assert get()[0] == 1
    put(("spent", "receipt"), refill=True)
    assert put(("spent", "receipt")) == 0
    assert get()[2] == "refill"
    for worse in (cp.OPEN, cp.PENDING, ("cancelled", None), ("spent", "other")):
        with pytest.raises(ValueError):
            put(worse, refill=True)
    with closing(cp.handle(p)) as db, pytest.raises(ValueError):
        f.read(db, "G", key.public_key())


def test_matched_restore_and_refill_groups(tmp_path, monkeypatch):
    cases = list(study.layouts())
    assert len(cases) == 90
    chosen = [
        c
        for c in cases
        if c[0]
        in {
            "four_FGH",
            "paired_FGH",
            "paired_FHG",
            "shared_FGH",
            "late_hidden",
            "late_returned",
            "honest_refill",
            "late_false",
            "receipt_gap",
            "all_reset",
            "virgin",
        }
    ]
    monkeypatch.setattr(study, "layouts", lambda: chosen)
    dest = tmp_path / "mini"
    study.collect(dest, 1)
    with (dest / "views.csv").open() as file:
        ids = {r["view"]: r["evidence"] for r in csv.DictReader(file)}
    assert ids["all_reset"] == ids["virgin"]
    assert ids["honest_refill"] == ids["late_false"]
    with (dest / "results.csv").open() as file:
        scores = {
            (r["view"], r["policy"], r["grade"]): int(r["n"])
            for r in csv.DictReader(file)
            if r["kind"] == "target"
        }
    for label in ("four_FGH", "paired_FGH", "late_returned"):
        assert scores[label, "digest", "held"] == 2
    for label in ("paired_FHG", "shared_FGH", "all_reset"):
        assert (
            scores[label, "original", "repeat"]
            == scores[label, "original", "violation"]
            == 1
        )
    assert scores["late_hidden", "digest", "false_history"] == 2
    assert (
        scores["late_false", "original", "held"]
        == scores["honest_refill", "original", "held"]
        == 2
    )
