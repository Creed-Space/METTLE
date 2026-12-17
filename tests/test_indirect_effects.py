"""Safety, availability and commit-order tests for the offline delayed writer."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import sqlite3
import pytest

from evaluation import indirect_effects as fx
from evaluation.archive_floor import connect
from evaluation.indirect_effects_study import setup, step
from evaluation.receiver_freshness_study import race

ROUTES = {"old": "legacy", "a": "fresh", "b": "fresh"}


def read(path, table):
    with closing(connect(path)) as db:
        return sorted(db.execute(f"SELECT * FROM {table}"))


def through(path, mode, policy, stop="drain"):
    for phase in ("enqueue", "handoff", "drain", "retry"):
        result = step(path, policy, mode, phase, ROUTES)
        if phase == stop:
            return result


@pytest.mark.parametrize("mode", ["delegated", "outbox"])
def test_first_worker_boundary(tmp_path, mode):
    p = tmp_path / "run"
    through(p, mode, "first", "handoff")
    assert read(p, "mutations") == []
    assert len(read(p, "outbox")) == 3
    assert len(read(p, "drafts")) == (3 if mode == "outbox" else 0)
    step(p, "first", mode, "drain", ROUTES)
    assert sum(row[1] - 1 for row in read(p, "legacy")) == 1


@pytest.mark.parametrize(
    "mode",
    [
        "queue",
        "delegated",
        "outbox",
        "flip",
        "peer",
        "cut_flip",
        "lost_ack",
        "mirror_legacy",
        "mirror_peer",
        "mirror_ok",
    ],
)
def test_bound_ends_at_authorised_endpoint(tmp_path, mode):
    p = tmp_path / "run"
    through(p, mode, "bound", "retry")
    expected = {(op, "primary", "fresh", op) for op in ("a", "b")}
    if mode == "mirror_ok":
        expected.update((op, "mirror", "fresh", "notice:" + op) for op in ("a", "b"))
    assert sorted(row[1:] for row in read(p, "mutations")) == sorted(expected)
    assert sorted(read(p, "receipts")) == sorted(expected)
    assert all(row[1:4] == (1, 1, 1) for row in read(p, "legacy"))


def test_inline_and_deferred(tmp_path):
    a, b = tmp_path / "inline", tmp_path / "delayed"
    assert {r[-1] for r in through(a, "inline", "first", "handoff")} == {"denied"}
    assert read(a, "mutations") == read(a, "receipts") == []
    through(b, "mirror_legacy", "first", "handoff")
    assert len(read(b, "outbox")) == 2
    assert all(row[1] == 1 for row in read(b, "legacy"))
    step(b, "first", "mirror_legacy", "drain", ROUTES)
    assert sum(row[1] - 1 for row in read(b, "legacy")) == 2


def test_lost_ack_cut_and_replay(tmp_path):
    p = tmp_path / "run"
    through(p, "cut_flip", "bound")
    assert read(p, "receipts") == read(p, "mutations") == []
    step(p, "bound", "cut_flip", "retry", ROUTES)
    before = read(p, "mutations")
    outcomes = fx.consume(p, "bound", "retry")
    assert sorted(r[-1] for r in outcomes) == ["retry", "retry", "unapproved"]
    assert read(p, "mutations") == before


def test_worker_cannot_rewrite_consent(tmp_path):
    p = tmp_path / "run"
    through(p, "outbox", "bound", "handoff")
    with fx.worker(p, "bound", "consumer") as c:
        for table in ("grants", "routes", "pins", "legacy"):
            with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
                c.execute(f"DELETE FROM {table}")
    with pytest.raises(ValueError):
        fx.consume(p, "unknown", "consumer")


def test_unissued_child(tmp_path):
    p = tmp_path / "run"
    setup(p, "outbox", ROUTES)
    with closing(connect(p)) as c, c:
        c.execute("INSERT INTO outbox VALUES('a','primary')")
    assert fx.consume(p, "bound", "consumer") == [("a", "primary", "orphan")]
    assert not read(p, "mutations")


def test_concurrent_consumers(tmp_path):
    p = tmp_path / "run"
    through(p, "outbox", "bound", "handoff")
    with ThreadPoolExecutor(2) as pool:
        results = race(
            pool,
            0,
            lambda: fx.consume(p, "bound", "consumer"),
            lambda: fx.consume(p, "bound", "retry"),
        )
    for op in ("a", "b"):
        assert sorted(
            result for batch in results for key, edge, result in batch if key == op
        ) == ["applied", "retry"]
    assert len(read(p, "mutations")) == len(read(p, "receipts")) == 2


def test_revocation_before_drain(tmp_path):
    p = tmp_path / "run"
    through(p, "withdraw", "bound")
    assert read(p, "receipts") == [("b", "primary", "fresh", "b")]
