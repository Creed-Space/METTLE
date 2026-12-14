from contextlib import closing
import sqlite3

import pytest
from evaluation.producer_checkpoint import (
    SOURCE,
    SINK,
    checkpoint,
    produce,
    evaluate,
    deliver,
)


def test_sequence_and_binding():
    other = [
        ("grant", "event", 1, "T"),
        checkpoint("a", "grant", ["T"]),
        checkpoint("a", "observer", []),
    ]
    events = [("monitor", "event", i, "ready") for i in range(1, 4)]
    end = checkpoint("a", "monitor", ["ready"] * 3)
    packets = [*other, end, events[0], events[2]]
    assert evaluate("a", "T", packets) == "waiting"
    packets.extend([events[1], end])
    assert evaluate("a", "T", packets) == "ready"
    assert evaluate("b", "T", packets) == "conflict"
    assert evaluate("a", "Z", packets) == "conflict"
    assert (
        evaluate("a", "T", packets + [("monitor", "event", 2, "different")])
        == "conflict"
    )
    assert evaluate("a", "T", packets + [checkpoint("a", "monitor", [])]) == "conflict"
    assert evaluate("a", "T", packets + [("monitor", "event", 4, "withdraw")]) == "veto"


def test_restart_and_fence(tmp_path):
    path = tmp_path / "monitor"
    with closing(sqlite3.connect(path)) as db:
        db.executescript(SOURCE)
        produce(db, "b", "monitor", "ready")
        end = produce(db, "b", "monitor")
    with closing(sqlite3.connect(path)) as db:
        assert produce(db, "b", "monitor") == end
        with pytest.raises(ValueError, match="already closed"):
            produce(db, "b", "monitor", "withdraw")


def test_rollback_and_retry():
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(SINK)
        for m in [
            ("grant", "event", 1, "T"),
            checkpoint("a", "grant", ["T"]),
            checkpoint("a", "monitor", []),
        ]:
            assert deliver(db, "a", "T", m) == "waiting"
        db.execute(
            "CREATE TRIGGER fail BEFORE INSERT ON audit BEGIN SELECT RAISE(ABORT,'stop'); END"
        )
        end = checkpoint("a", "observer", [])
        with pytest.raises(sqlite3.IntegrityError):
            deliver(db, "a", "T", end)
        assert not db.execute("SELECT * FROM effects").fetchall()
        db.execute("DROP TRIGGER fail")
        assert deliver(db, "a", "T", end) == "consumed"
        assert deliver(db, "a", "T", end) == "duplicate"
