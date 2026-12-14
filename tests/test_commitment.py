from contextlib import closing
import sqlite3
import pytest

from evaluation.commitment import SENDER, RECEIVER, authorise, receive, execute
from evaluation.admission import SINK, cancel
from evaluation.sender_outbox import SCHEMA, enqueue, seal, ROUTES
from evaluation.decoder_study import digest


@pytest.fixture
def pair():
    with (
        closing(sqlite3.connect(":memory:")) as a,
        closing(sqlite3.connect(":memory:")) as b,
    ):
        a.executescript(SCHEMA + SENDER)
        b.executescript(SINK + RECEIVER)
        enqueue(a, "k", "t")
        seal(a, "k")
        with a:
            for r in ROUTES:
                a.execute(
                    "INSERT INTO acks VALUES (?,?,?,?)",
                    ("k", "grant", r, digest(["k", "grant", "t", r])),
                )
        yield a, b


def test_scope_and_retry(pair):
    a, b = pair
    proof = authorise(a, "k", "t", "one")
    assert proof and authorise(a, "k", "t", "one") == proof
    assert authorise(a, "k", "t", "two") is None
    for key in [("x", "t", "one"), ("k", "x", "one"), ("k", "t", "two")]:
        assert receive(b, *key, proof) == "rejected"
    assert receive(b, "k", "t", "one", proof) == "received"
    assert execute(b, "k", "t", "two") == "held"
    assert execute(b, "k", "t", "one") == "executed"
    assert execute(b, "k", "t", "one") == "duplicate"


def test_notice_precedes_delayed_reply(pair):
    a, b = pair
    proof = authorise(a, "k", "t", "one")
    enqueue(a, "k")
    assert authorise(a, "k", "t", "one") is None
    cancel(b, "k")
    receive(b, "k", "t", "one", proof)
    assert execute(b, "k", "t", "one") == "veto"


def test_sender_withdrawal_alone_cannot_recall_inflight_reply(pair):
    a, b = pair
    proof = authorise(a, "k", "t", "one")
    enqueue(a, "k")
    receive(b, "k", "t", "one", proof)
    assert execute(b, "k", "t", "one") == "executed"


def test_missing_permission_and_receipts(pair):
    a, b = pair
    with a:
        a.execute("DELETE FROM acks")
    assert authorise(a, "k", "t", "one") is None
    assert execute(b, "k", "t", "one") == "held"


def test_effect_rollback(pair):
    a, b = pair
    receive(b, "k", "t", "one", authorise(a, "k", "t", "one"))
    b.execute(
        "CREATE TRIGGER fail AFTER INSERT ON executions BEGIN SELECT RAISE(ABORT,'stop'); END"
    )
    with pytest.raises(sqlite3.IntegrityError):
        execute(b, "k", "t", "one")
    assert not b.execute("SELECT * FROM executions").fetchall()
    b.execute("DROP TRIGGER fail")
    assert execute(b, "k", "t", "one") == "executed"
