from contextlib import closing
import sqlite3
import pytest
from evaluation.admission import WITNESS, SINK, cancel, consume, record, freeze
from evaluation.admission_study import evidence, send
from evaluation.producer_checkpoint import ROSTER


@pytest.fixture
def ready(tmp_path):
    sink = tmp_path / "sink"
    witness = tmp_path / "witness"
    token, msg = evidence("a", "choice")
    with closing(sqlite3.connect(witness)) as w, closing(sqlite3.connect(sink)) as d:
        w.executescript(WITNESS)
        d.executescript(SINK)
        for c in "GR":
            source, _, n, v = msg[c]
            assert record(w, "a", source, n, v)
        for src in ROSTER:
            assert freeze(w, "a", src)
        for c in "GRgfo":
            send(d, "a", msg[c])
    return sink, witness, "a", token


def test_missing_store_and_recovery(ready):
    sink, witness, key, token = ready
    missing = witness.with_name("absent")
    assert consume(sink, missing, key, token) == "unavailable"
    assert not missing.exists()
    assert consume(*ready) == "consumed"
    assert consume(*ready) == "duplicate"


@pytest.mark.parametrize("route", [0, 1])
def test_cancel_after_seal(ready, route):
    with closing(sqlite3.connect(ready[route])) as db:
        cancel(db, "a")
    assert consume(*ready) == "cancelled"


def test_gap_retry_and_conflict():
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(WITNESS)
        token = record(db, "a", "monitor", 2, "ready")
        assert not freeze(db, "a", "monitor")
        record(db, "a", "monitor", 1, "ready")
        assert freeze(db, "a", "monitor")
        assert record(db, "a", "monitor", 2, "ready") == token
        assert record(db, "a", "monitor", 2, "changed") is None
        assert db.execute("select count(*) from stops").fetchone() == (1,)


def test_damaged_history(ready):
    with closing(sqlite3.connect(ready[1])) as w:
        with w:
            w.execute("UPDATE receipts SET body='other' WHERE source='monitor'")
    assert consume(*ready) == "damaged"


def test_no_ack_on_write_failure(ready):
    with closing(sqlite3.connect(ready[1])) as w:
        w.execute(
            "CREATE TRIGGER fail BEFORE INSERT ON receipts BEGIN SELECT RAISE(ABORT,'stop'); END"
        )
        with pytest.raises(sqlite3.IntegrityError):
            record(w, "b", "grant", 1, "x")
        assert not w.execute("SELECT * FROM receipts WHERE batch='b'").fetchall()
