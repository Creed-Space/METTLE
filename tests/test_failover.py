from contextlib import closing
import sqlite3
import pytest

from evaluation.failover import accept, connect, prepare, propose, vote
from evaluation.failover_study import initialise


@pytest.fixture
def nodes(tmp_path):
    initialise(tmp_path)
    return tmp_path


def test_stale_writer_and_stale_successor(nodes):
    assert prepare(nodes, "x", "AB", 1) == ()
    assert propose(nodes, "x", "BC", 2, "withdraw") == ("ack", ("withdraw",))
    assert not accept(nodes, "x", "AB", 1, ("use:old",))
    assert propose(nodes, "x", "AC", 3, "use:new") == ("blocked", ("withdraw",))
    assert propose(nodes, "x", "AB", 2, "use:old")[0] == "held"


def test_no_double_count_or_double_vote(nodes):
    assert propose(nodes, "x", "AAA", 1, "use:solo")[0] == "held"
    assert vote(nodes, "A", "x", 2) == (0, ())
    assert vote(nodes, "A", "x", 2, ("withdraw",)) == (2, ("withdraw",))
    assert vote(nodes, "A", "x", 2, ("use:bad",)) is None


def test_rollback_retains_promise(nodes):
    assert prepare(nodes, "x", "AB", 1) == ()
    with closing(connect(nodes, "A")) as db:
        db.execute(
            "CREATE TRIGGER fail BEFORE INSERT ON audit BEGIN SELECT RAISE(ABORT,'stop'); END"
        )
        with pytest.raises(sqlite3.IntegrityError):
            vote(nodes, "A", "x", 1, ("withdraw",))
        assert db.execute("select promise,accepted from voter").fetchall() == [(1, 0)]


def test_unconfirmed_is_ambiguous(nodes):
    for key, next_nodes, expected in [
        ("seen", "AC", ("withdraw",)),
        ("missed", "BC", ()),
    ]:
        assert propose(nodes, key, "AB", 1, "withdraw", deliver="A") == (
            "unknown",
            None,
        )
        assert propose(nodes, key, next_nodes, 2, "sync") == ("synced", expected)


def test_retry_does_not_duplicate_use(nodes):
    assert propose(nodes, "x", "AB", 1, "use:a")[0] == "ack"
    assert propose(nodes, "x", "BC", 2, "use:a") == ("duplicate", ("use:a",))
    assert propose(nodes, "x", "AC", 3, "use:b") == ("ack", ("use:a", "use:b"))
