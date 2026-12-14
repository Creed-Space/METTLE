from contextlib import closing
import sqlite3
import pytest

from evaluation.admission import SINK, WITNESS
from evaluation.sender_outbox import SCHEMA, connect, consume, drain, enqueue, seal


@pytest.fixture
def ready(tmp_path):
    for name, schema in (("sender", SCHEMA), ("sink", SINK), ("witness", WITNESS)):
        with closing(sqlite3.connect(tmp_path / (name + ".sqlite"))) as db:
            db.executescript(schema)
    with closing(connect(tmp_path, "sender")) as db:
        enqueue(db, "a", "t")
        seal(db, "a")
    return tmp_path


def test_ack_loss(ready):
    drain(ready, lost={("a", "grant", "sink")})
    assert consume(ready, "a", "t") == "pending"
    drain(ready)
    assert consume(ready, "a", "t") == "consumed"
    assert consume(ready, "a", "t") == "duplicate"


def test_disconnected_sender(ready):
    drain(ready)
    sender = ready / "sender.sqlite"
    sender.rename(ready / "offline")
    assert consume(ready, "a", "t") == "unavailable"
    assert not sender.exists()


def test_missing_route(ready):
    w = ready / "witness.sqlite"
    w.rename(ready / "offline")
    drain(ready)
    assert consume(ready, "a", "t") == "unavailable"
    (ready / "offline").rename(w)
    drain(ready)
    assert consume(ready, "a", "t") == "consumed"


def test_conflict(ready):
    drain(ready)
    with closing(connect(ready, "sender")) as db:
        assert enqueue(db, "a", "other") == "withdraw"
        assert enqueue(db, "a", "t") == "duplicate"
    assert consume(ready, "a", "t") == "blocked"


def test_rollback_and_restart(ready):
    drain(ready)
    with closing(connect(ready, "sink")) as db:
        db.execute(
            "CREATE TRIGGER fail BEFORE INSERT ON audit BEGIN SELECT RAISE(ABORT,'stop'); END"
        )
        with pytest.raises(sqlite3.IntegrityError):
            consume(ready, "a", "t")
        assert not db.execute("select * from effects").fetchall()
        db.execute("DROP TRIGGER fail")
    assert consume(ready, "a", "t") == "consumed"


def test_wrong_proof(ready):
    drain(ready)
    with closing(connect(ready, "sender")) as db:
        with db:
            db.execute("UPDATE acks SET proof='bad' WHERE route='sink'")
    assert consume(ready, "a", "t") == "pending"
