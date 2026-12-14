from contextlib import closing
import json
import sqlite3

import pytest
from evaluation.corroborated import repair
from evaluation.freshness import db, init, mark, provision
from evaluation.unanimous import record

CASE = ("case", "genesis", 2)
INC = "original"
A = (1, "genesis", "a", "XYZ")
ARGS = (CASE, "Y", INC, [A])


@pytest.fixture
def store(tmp_path):
    init(tmp_path)
    provision(tmp_path, CASE, "Y")
    target = mark(*ARGS)
    with closing(db(tmp_path, "local")) as c, c:
        c.execute("UPDATE journals SET entries=?", (json.dumps([A]),))
    with closing(sqlite3.connect(tmp_path / "archive.sqlite")) as c, c:
        c.execute("CREATE TABLE receipts(k,slot,inc,n,head)")
        c.execute("INSERT INTO receipts VALUES ('case','Y',?,?,?)", target)
    assert record(tmp_path, "L", "case", "Y", mark(CASE, "Y", INC, []), target)
    return tmp_path


@pytest.mark.parametrize("fault", ["duplicate", "retired", "wrong_slot", "fork"])
def test_archive_rejection(store, fault):
    with closing(sqlite3.connect(store / "archive.sqlite")) as c, c:
        c.execute(
            {
                "duplicate": "INSERT INTO receipts SELECT * FROM receipts",
                "retired": "UPDATE receipts SET inc='old'",
                "wrong_slot": "UPDATE receipts SET slot='X'",
                "fork": "UPDATE receipts SET head='different'",
            }[fault]
        )
    assert repair(store, *ARGS) == "uncorroborated"


def test_lost_survivor_before_lock(store):
    def remove():
        with closing(db(store, "L")) as c, c:
            c.execute("DELETE FROM marks")

    assert repair(store, *ARGS, gate=remove) == "no_survivor"


def test_retry_after_interrupt(store):
    assert repair(store, *ARGS, cut=True) == "interrupted"
    assert repair(store, *ARGS) == "repaired"
    assert repair(store, *ARGS) == "retry"
    for node in "JKL":
        with closing(db(store, node)) as c:
            assert c.execute(
                "SELECT count(*) FROM transitions WHERE n=1"
            ).fetchone() == (1,)
