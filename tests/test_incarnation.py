from contextlib import closing
import sqlite3

import pytest

from evaluation.failover import connect as voter
from evaluation.incarnation import admit, ballot, gate, register, retire, withdraw
from evaluation.incarnation_study import setup

AB = [("A", 1), ("B", 1)]
BC = [("B", 1), ("C", 1)]


@pytest.fixture
def cluster(tmp_path):
    setup(tmp_path)
    register(tmp_path, "k")
    return tmp_path


def test_admission_needs_distinct_survivors(cluster):
    with gate(cluster) as db:
        assert retire(db, "k", "A", 1) == 2
    for voters in ([("B", 1)] * 2, [("A", 2), ("B", 1)], AB):
        assert admit(cluster, "k", ("A", 2), voters, 2) == "quarantine"
    assert admit(cluster, "k", ("A", 2), BC, 3) == "admitted"
    assert ballot(cluster, "k", AB, 4, "use:old")[0] == "held"
    assert ballot(cluster, "k", [("A", 2), ("B", 1)], 5, "use:ok")[0] == "ack"


def test_snapshot_rewind_after_admission(cluster):
    withdraw(cluster, "k")
    assert ballot(cluster, "k", AB, 1, "withdraw")[0] == "ack"
    with gate(cluster) as db:
        assert retire(db, "k", "A", 1) == 2
    assert admit(cluster, "k", ("A", 2), BC, 2) == "admitted"
    with closing(voter(cluster, "A")) as db, db:
        db.execute("UPDATE voter SET promise=0,accepted=0,history='[]'")
    assert ballot(cluster, "k", [("A", 2), ("C", 1)], 3, "use:bad")[0] == "held"
    assert admit(cluster, "k", ("A", 3), BC, 4) == "admitted"
    assert ballot(cluster, "k", [("A", 3), ("B", 1)], 5, "use:bad")[0] == "blocked"


def test_lost_sender_fails_closed(cluster):
    withdraw(cluster, "k")
    path = cluster / "outbox.sqlite"
    path.rename(cluster / "offline")
    with pytest.raises(sqlite3.OperationalError):
        ballot(cluster, "k", BC, 1, "use:bad")
    assert not path.exists()
    (cluster / "offline").rename(path)
    assert ballot(cluster, "k", BC, 2, "use:bad")[0] == "pending"


def test_interruption_between_copy_and_activation(cluster):
    with gate(cluster) as db:
        assert retire(db, "k", "A", 1) == 2
        db.execute(
            "CREATE TRIGGER fail BEFORE INSERT ON log WHEN NEW.action='admitted' BEGIN SELECT RAISE(ABORT,'stop'); END"
        )
    with pytest.raises(sqlite3.IntegrityError):
        admit(cluster, "k", ("A", 2), BC, 1)
    assert ballot(cluster, "k", [("A", 2), *BC], 2, "use:bad")[0] == "held"
