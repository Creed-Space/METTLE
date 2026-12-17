"""Controlled SQLite receivers, a process-isolated collector and evidence loss."""

from contextlib import closing
import csv
import json
import sqlite3
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import pytest

from evaluation import write_history as h, write_history_study as w
from evaluation import write_history_results as scores


@pytest.fixture(scope="module")
def captured(tmp_path_factory):
    p = tmp_path_factory.mktemp("history")
    w.collect(p / "run", 1)
    scores.assess(p / "run", p / "results", 1)
    return p


def csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def test_real_receiver_repeats_unchanged_rows_but_excludes_rollback(tmp_path):
    home = tmp_path / "fixture"
    w.rec.fixture(home, 0, 3)
    p = tmp_path / "test.sqlite"
    w.instrument(home / "original" / "receiver.sqlite", p)
    with (
        closing(sqlite3.connect(p, isolation_level=None)) as db,
        closing(w.rec.reader(p)) as reader,
    ):
        w.setup(db)
        db.execute("BEGIN IMMEDIATE")
        db.execute("UPDATE effects SET uses=uses")
        assert len(w.feed(db)) == 2 and not w.feed(reader)
        db.execute("ROLLBACK")
        assert not w.feed(reader)
        db.execute("UPDATE effects SET uses=uses")
        first = Path(str(p) + "-wal").read_bytes()
        before = w.feed(reader)
        assert len(before) == 2 and all(r[2] == r[3] for r in before)
        db.execute("BEGIN")
        db.execute("SAVEPOINT ignored")
        db.execute("UPDATE events SET active=active")
        db.execute("ROLLBACK TO ignored")
        db.execute("RELEASE ignored")
        r = db.execute("SELECT * FROM events WHERE edge='Nebula'").fetchone()
        db.execute("DELETE FROM events WHERE edge='Nebula'")
        db.execute("INSERT INTO events VALUES(?,?,?,?,?,?,?)", r)
        assert w.feed(reader) == before
        db.execute("COMMIT")
        final = Path(str(p) + "-wal").read_bytes()
        assert h.boundaries(final) == [len(first), len(final)]
        assert w.feed(reader) == before + [
            ["events", "DELETE", list(r), None],
            ["events", "INSERT", None, list(r)],
        ]
        for pos in (0, 16, 25, 40, 52, len(final) - 1):
            bad = bytearray(final)
            bad[pos] ^= 1
            with pytest.raises(ValueError):
                h.boundaries(bytes(bad))
        for tail in (b"", final[:32], final[:-1], final + b"x"):
            with pytest.raises(ValueError):
                h.boundaries(tail)


def test_separate_marks_and_external_recovery(captured):
    rows = csv_rows(captured / "results" / "episodes.csv")
    assert len(rows) == 30
    assert {r["history"] for r in rows} == {"complete"}
    assert {r["final"] for r in rows} == {"correct"}
    assert all(r["missing_receipt"] == r["stale_bound"] == "unknown" for r in rows)
    assert all(
        r["actual_bound"] == "incomplete" and r["stale_unbound"] == "complete"
        for r in rows
    )
    assert all(r["no_first_group"] == r["no_first_state"] == "unknown" for r in rows)
    assert sum(r["continuity"] == "broken" for r in rows) == 17
    assert sum(r["no_last_state"] == "broken" for r in rows) == 17
    lost = [r for r in rows if r["resets"] == "1"]
    assert len(lost) == 6 and all(
        r["writes"] == "8" and r["local"] == "0" for r in lost
    )


def test_compatible_states_and_flattened_streams_are_weaker(captured):
    rows = csv_rows(captured / "results" / "claims.csv")
    assert {r["history"] for r in rows if r["claim"] == "honest"} == {"complete"}
    assert {r["history"] for r in rows if r["claim"] != "honest"} == {"incomplete"}
    for r in rows:
        if r["claim"] in {
            "omit_same",
            "shift",
            "omit_round_trip",
            "include_rollback",
            "reorder",
        }:
            assert r["states_only"] == "complete"
        if r["claim"] in {"merge", "shift"}:
            assert r["flat"] == "complete"
        if r["claim"] in {"omit_same", "omit_effect", "omit_round_trip"}:
            assert r["no_receipt"] == "incomplete"
    assert any(r["local_only"] == "incomplete" and r["claim"] == "honest" for r in rows)
    assert any(
        r["local_only"] == "complete" and r["claim"] == "omit_all_rows" for r in rows
    )


def test_receipt_scope_and_wrong_digest_even_with_same_ordinal():
    signer = Ed25519PrivateKey.generate()
    public = signer.public_key()
    key = ["receiver-A", "attempt", 3, "before", "after"]
    ticket = h.attest(signer, key, "vacuum")
    assert h.certified(public, key, ticket) == "vacuum"
    for i, other in enumerate(
        ("receiver-B", "sibling", 2, "different-start", "different-end")
    ):
        wrong = key[:i] + [other] + key[i + 1 :]
        assert h.certified(public, wrong, ticket) is None
        assert h.certified(public, key, h.attest(signer, wrong, "vacuum")) is None
    assert h.certified(Ed25519PrivateKey.generate().public_key(), key, ticket) is None
    ticket[0][2] = "reindex"
    assert h.certified(public, key, ticket) is None


def test_unavailable_is_distinct_from_an_observed_omission(captured):
    root = captured / "run"
    t = next(scores.readings(root, "trials"))
    row = json.loads((root / t["fixture"] / "anchor.json").read_text())
    public = h.public_key(root)
    g, s, c = (
        scores.index(root, k)[t["run"]] for k in ("groups", "states", "receipts")
    )
    keys, support = scores.verify(root, t, row, g, s, c, public)
    assert h.completeness(support, None) == "unknown"
    assert h.completeness(support, []) == "incomplete"
    assert h.execution(row, keys, {}) == "unknown"
    assert h.execution(row, keys, {1: s[1]}) == "broken"
    assert h.execution(row, keys, {1: s[2], 2: s[1], 3: s[3], 4: s[4]}) == "unknown"
    assert (
        h.completeness(h.witnessed(public, keys, {1: g[2], 2: g[1]}, c), t["report"])
        == "unknown"
    )
    assert h.completeness(h.witnessed(public, keys, g, {}), t["report"]) == "unknown"
    # Even an incomplete archive can retain positive evidence of another omission.
    assert (
        h.completeness(
            h.witnessed(public, keys, g, {}), dict(scores.variants(t))["omit_same"]
        )
        == "incomplete"
    )
    bad = dict(s)
    bad[1] = s[2]
    with pytest.raises(ValueError):
        scores.verify(root, t, row, g, bad, c, public)
