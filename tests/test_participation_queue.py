from contextlib import closing
from dataclasses import replace
from itertools import permutations
import sqlite3
import pytest
from evaluation.participation_queue import SCHEMA, step
from evaluation.queue_study import setup


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "queue.sqlite"
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(SCHEMA)
    return path


def test_boundary(db):
    for order in permutations("SWC"):
        s, ops = setup("".join(order), "choice")
        results = [step(db, s, *ops[k]) for k in "GVgv" + "".join(order) + "CC"]
        assert results.count("consumed") == int(order == ("S", "C", "W"))


@pytest.mark.parametrize(
    "seq", ["GVgvFC", "HVvSC", "GVgSC", "GVBgvSC", "GVgvSPC", "GVgvSDC", "GVgvSXCW"]
)
def test_holds(db, seq):
    s, ops = setup("record", "direct")
    for k in seq:
        if seq == "GVgvSXCW" and k == "C":
            assert step(db, replace(s, revision=2), *ops[k]) == "held"
        else:
            assert step(db, s, *ops[k]) != "consumed"


def test_recovery(db):
    s, ops = setup("a", "choice")
    for k in "VGSCvvCgg":
        assert step(db, s, *ops[k]) != "consumed"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(
            "CREATE TRIGGER fail BEFORE INSERT ON audit BEGIN SELECT RAISE(ABORT,'stop'); END"
        )
        with pytest.raises(sqlite3.IntegrityError):
            step(db, s, *ops["C"])
        assert not conn.execute("SELECT * FROM effects").fetchall()
        conn.execute("DROP TRIGGER fail")
    assert [step(db, s, *ops["C"]) for _ in range(2)] == ["consumed", "held"]
