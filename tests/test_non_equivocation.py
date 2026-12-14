from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import sqlite3
from threading import Barrier
import pytest

from evaluation.non_equivocation import init, connect, state, vote, certify

CASE = ("case", "g", 2)
A = (1, "g", "a", "XYZ")
B = (1, "g", "b", "XYZ")


@pytest.fixture
def store(tmp_path):
    init(tmp_path)
    return tmp_path


def test_race_and_restart(store):
    gate = Barrier(2, timeout=10)

    def attempt(proposal):
        gate.wait()
        return vote(store, "X", CASE, proposal)

    with ThreadPoolExecutor(2) as pool:
        result = list(pool.map(attempt, [A, B]))
    assert sum(result) == 1
    for p, v in zip([A, B], result, strict=True):
        assert vote(store, "X", CASE, p) == v
    with closing(connect(store, "X")) as db:
        assert db.execute("SELECT count(*) FROM journal").fetchone() == (1,)


def test_history_protection(store):
    assert vote(store, "X", CASE, A)
    with closing(connect(store, "X")) as db:
        for sql in (
            "DELETE FROM journal",
            "UPDATE journal SET root='b'",
            "INSERT OR REPLACE INTO journal SELECT * FROM journal",
        ):
            with pytest.raises(sqlite3.IntegrityError, match="immutable"), db:
                db.execute(sql)
        assert state(db, "X", *CASE)[5] == {1: A}
    assert not vote(store, "X", CASE, B)


def test_gap_and_history_loss(store):
    for n in "XYZ":
        vote(store, n, CASE, A)
    assert certify(store, CASE, A, "XY", "XYZ")
    assert not vote(store, "X", CASE, (2, "b", "other", "XYZ"))
    assert not vote(store, "X", CASE, (3, "a", "gap", "XYZ"))
    assert vote(store, "X", CASE, (2, "a", "next", "XYZ"))
    with closing(connect(store, "X")) as src, closing(connect(store, "T")) as dst, dst:
        rows = src.execute("SELECT * FROM journal WHERE i!=2 ORDER BY i").fetchall()
        dst.executemany("INSERT INTO journal VALUES (?,?,?,?,?,?,?,?,?)", rows)
        with pytest.raises(ValueError, match="broken chain"):
            state(dst, "X", *CASE)


def test_duplicate_sponsors_and_quarantine(store):
    assert vote(store, "X", CASE, A)
    assert not certify(store, CASE, A, "XXX", "T")
    assert not vote(store, "T", CASE, A)
    assert vote(store, "Y", CASE, A)
    assert certify(store, CASE, A, "XY", "XYZ")
    assert not vote(store, "Y", CASE, B)
    assert not vote(store, "T", CASE, (2, "a", "new", "TYZ"))


def test_split_without_unused_votes_stays_held(store):
    case = ("split", "g", 3)
    for n, entry in zip("XYZ", [A, A, B], strict=True):
        assert vote(store, n, case, entry)
    assert not certify(store, case, A, "XYZ", "XYZ")
    assert not certify(store, case, B, "XYZ", "XYZ")
    assert not vote(store, "Z", case, A)
    assert not vote(store, "Y", case, (2, "a", "next", "XYZ"))
