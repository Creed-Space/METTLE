from contextlib import closing
import sqlite3
import pytest

from evaluation import incarnation as inc, witness as w
from evaluation.incarnation_study import setup


@pytest.fixture
def cluster(tmp_path):
    setup(tmp_path)
    with closing(inc.connect(tmp_path, "registry")) as db:
        db.executescript(w.REGISTRY)
    for name in "XYZT":
        with closing(sqlite3.connect(tmp_path / (name + ".sqlite"))) as db:
            db.executescript(w.WITNESS)
    return tmp_path, w.bootstrap(tmp_path, "k")


def test_exact_retry_and_no_siblings(cluster):
    p, prior = cluster
    nxt = (1, prior[3], "XYZ", "child")
    assert w.sign(p, "X", "k", nxt)
    assert w.sign(p, "X", "k", nxt)
    assert not w.sign(p, "X", "k", prior)
    assert not w.sign(p, "X", "k", (1, prior[3], "XYZ", "sibling"))
    assert not w.sign(p, "X", "k", (3, "child", "XYZ", "skip"))
    assert not w.sign(p, "X", "k", (2, "wrong", "XYZ", "bad"))


def test_no_quorum_and_late_return(cluster):
    p, _ = cluster
    assert w.witnessed(p, "k", "AB", 1, "use:x", "XXX", 2) == "no_read_quorum"
    assert w.witnessed(p, "k", "AB", 2, "use:x", "XY", 3) == "no_write_quorum"
    assert inc.state(p, "k", "A") is None
    assert w.witnessed(p, "k", "AB", 3, "use:x", "XYZ", 3) == "ack"


def test_late_withdrawal_and_rotation(cluster):
    p, _ = cluster
    inc.withdraw(p, "k")
    assert w.witnessed(p, "k", "AB", 1, "withdraw", "X", 2) == "no_read_quorum"
    assert w.witnessed(p, "k", "AB", 2, "use:x", "XYZ", 2) == "pending"
    assert w.witnessed(p, "k", "AB", 3, "withdraw", "XYZ", 2) == "ack"
    assert w.rotate(p, "k", "YZT", 2) == "replaced"
    assert w.witnessed(p, "k", "AC", 4, "use:x", "XY", 2) == "no_read_quorum"
    assert w.witnessed(p, "k", "AC", 5, "use:x", "YT", 2) == "blocked"


def test_replacement_requires_current_survivors(cluster):
    p, _ = cluster
    assert w.witnessed(p, "k", "AB", 1, "use:x", "XY", 2) == "ack"
    assert w.rotate(p, "k", "XYZT", 2) == "quarantine"
    assert w.read(p, "T", "k") is None


def test_interruption_holds_and_retains_pending(cluster):
    p, _ = cluster
    inc.withdraw(p, "k")
    assert w.witnessed(p, "k", "AB", 1, "withdraw", "XYZ", 3, limit=2) == "uncertified"
    assert w.witnessed(p, "k", "AC", 2, "use:x", "XYZ", 3) == "tampered"
    with closing(inc.connect(p, "outbox")) as db:
        assert db.execute("SELECT k FROM pending").fetchall() == [("k",)]


def test_no_registry_commit_after_write_error(cluster):
    p, original = cluster
    with inc.gate(p) as db:
        db.execute(
            "CREATE TRIGGER fail BEFORE INSERT ON heads BEGIN SELECT RAISE(ABORT,'stop'); END"
        )
    with pytest.raises(sqlite3.IntegrityError):
        w.witnessed(p, "k", "AB", 1, "use:x", "XYZ", 2)
    with inc.gate(p) as db:
        assert w.current(db, "k") == original
    assert w.witnessed(p, "k", "AC", 2, "use:x", "XYZ", 2) == "no_read_quorum"
