from contextlib import closing
import sqlite3
import pytest

from evaluation.provisional import SENDER, RECEIVER, prepare, lookup, finalise, settle
from evaluation.admission import cancel, SINK
from evaluation.sender_outbox import SCHEMA, enqueue, seal, ROUTES
from evaluation.decoder_study import digest

ARGS = ("b", "token", "r")


@pytest.fixture
def pair():
    with (
        closing(sqlite3.connect(":memory:")) as a,
        closing(sqlite3.connect(":memory:")) as b,
    ):
        a.executescript(SCHEMA + SENDER)
        b.executescript(SINK + RECEIVER)
        enqueue(a, "b", "token")
        seal(a, "b")
        with a:
            for route in ROUTES:
                a.execute(
                    "INSERT INTO acks VALUES (?,?,?,?)",
                    ("b", "grant", route, digest(["b", "grant", "token", route])),
                )
        yield a, b


def test_abort_discards(pair):
    a, b = pair
    receipt = prepare(b, *ARGS)
    assert receipt and not b.execute("select * from applied").fetchall()
    enqueue(a, "b")
    reply = finalise(a, *ARGS, receipt)
    assert reply == (receipt, "abort")
    assert settle(b, *ARGS, reply) == "discarded"
    assert not lookup(b, *ARGS) and not prepare(b, *ARGS)
    assert not b.execute("select * from applied").fetchall()


def test_binding(pair):
    a, b = pair
    receipt = prepare(b, *ARGS)
    assert not prepare(b, "b", "token", "other")
    for args in [("z", "token", "r"), ("b", "other", "r"), ("b", "token", "other")]:
        assert finalise(a, *args, receipt) is None
    assert settle(b, *ARGS, ("wrong", "commit")) == "held"
    assert settle(b, *ARGS, None) == "held"
    assert lookup(b, *ARGS) == receipt


def test_lost_reply_and_local_notice(pair):
    a, b = pair
    receipt = prepare(b, *ARGS)
    reply = finalise(a, *ARGS, receipt)
    enqueue(a, "b")
    assert finalise(a, *ARGS, receipt) == reply == (receipt, "commit")
    cancel(b, "b")
    assert settle(b, *ARGS, reply) == "suppressed"
    assert settle(b, *ARGS, reply) == "duplicate"
    assert not b.execute("select * from applied").fetchall()


def test_rollback_and_retry(pair):
    a, b = pair
    receipt = prepare(b, *ARGS)
    reply = finalise(a, *ARGS, receipt)
    b.execute(
        "CREATE TRIGGER fail BEFORE INSERT ON resolved BEGIN SELECT RAISE(ABORT,'stop'); END"
    )
    with pytest.raises(sqlite3.IntegrityError):
        settle(b, *ARGS, reply)
    assert lookup(b, *ARGS) == receipt
    assert not b.execute("select * from applied").fetchall()
    b.execute("DROP TRIGGER fail")
    assert settle(b, *ARGS, reply) == "applied"
    assert settle(b, *ARGS, reply) == "duplicate"


def test_sender_crash_before_commit(pair):
    a, b = pair
    receipt = prepare(b, *ARGS)
    a.execute(
        "CREATE TRIGGER fail AFTER INSERT ON decisions BEGIN SELECT RAISE(ABORT,'stop'); END"
    )
    with pytest.raises(sqlite3.IntegrityError):
        finalise(a, *ARGS, receipt)
    a.execute("DROP TRIGGER fail")
    enqueue(a, "b")
    assert finalise(a, *ARGS, receipt) == (receipt, "abort")
