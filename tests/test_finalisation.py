from contextlib import closing
from dataclasses import replace
import sqlite3

import pytest
from evaluation.finalisation import SCHEMA, apply
from evaluation.finalisation_study import commands
from evaluation.review_capture import Snapshot


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "test.sqlite"
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(SCHEMA)
    return path


def test_pending_crosses_catalogue_versions(db):
    s = Snapshot("A", 1, ())
    cmd = commands(s)
    for k in "GV":
        apply(db, s, *cmd[k])
    assert apply(db, replace(s, revision=2), *cmd["P"]) == "blocked"
    for k in "RCN":
        assert apply(db, s, *cmd[k]) == "held"


def test_renewal_and_replay(db):
    s = Snapshot("A", 1, ())
    cmd = commands(s)
    assert [apply(db, s, *cmd[x]) for x in "GVGRCCNN"] == [
        "granted",
        "recorded",
        "held",
        "granted",
        "held",
        "held",
        "consumed",
        "held",
    ]


def test_rollback_before_commit(db):
    s = Snapshot("A", 1, ())
    cmd = commands(s)
    for k in "GV":
        apply(db, s, *cmd[k])
    with closing(sqlite3.connect(db)) as conn:
        conn.execute(
            "CREATE TRIGGER fail BEFORE INSERT ON log BEGIN SELECT RAISE(ABORT,'stop'); END"
        )
        with pytest.raises(sqlite3.IntegrityError):
            apply(db, s, *cmd["C"])
        assert not conn.execute("SELECT * FROM effects").fetchall()
        conn.execute("DROP TRIGGER fail")
    assert apply(db, s, *cmd["C"]) == "consumed"


def test_option_substitution(db):
    s = Snapshot("A", 1, (("yes", "engages"), ("no", "misses")))
    cmd = commands(s)
    for k in "GV":
        apply(db, s, *cmd[k])
    assert apply(db, s, *cmd["X"]) == "held"
    assert apply(db, replace(s, options=s.options[::-1]), *cmd["C"]) == "consumed"
