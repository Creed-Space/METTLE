from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import pytest
from evaluation.archive_floor import connect
from evaluation.spent_operation import init, operation_id, receive

ROW = ("key", "Y", "original", 3, "digest", 0, "ticket", "final", 0)


@pytest.fixture
def p(tmp_path):
    path = tmp_path / "receiver"
    init(path)
    return path


def test_id_survives_transport_changes(p):
    retry = ("key", "Y", "replacement", 3, "digest", 2, "renewed", "final", 7)
    assert operation_id(ROW) == operation_id(retry)
    status, receipt = receive(p, ROW)
    assert status == "accepted"
    assert receive(p, retry) == ("retry", receipt)


@pytest.mark.parametrize("field,value", [(0, "other"), (1, "Z"), (3, 4)])
def test_distinct_operations(p, field, value):
    other = list(ROW)
    other[field] = value
    assert operation_id(other) != operation_id(ROW)
    assert receive(p, ROW)[0] == receive(p, other)[0] == "accepted"


@pytest.mark.parametrize("cut", ["register", "effect"])
def test_rollback(p, cut):
    assert receive(p, ROW, cut=cut) == ("interrupted", None)
    with closing(connect(p / "receiver.sqlite")) as c:
        assert c.execute("SELECT count(*) FROM effects").fetchone() == (0,)
    assert receive(p, ROW)[0] == "accepted"


def test_opposing_race(p):
    gate = Barrier(2, timeout=10)

    def run(action):
        gate.wait()
        return receive(p, (*ROW[:7], action, 0))[0]

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(run, ["final", "cancelled"]))
    assert sorted(results) == ["accepted", "conflict"]
    with closing(connect(p / "receiver.sqlite")) as c:
        assert c.execute("SELECT count(*) FROM effects").fetchone() == (
            int(results[0] == "accepted"),
        )


def test_corrupt_effect_is_not_reapplied(p):
    receive(p, ROW)
    with closing(connect(p / "receiver.sqlite")) as c, c:
        c.execute("DELETE FROM effects")
    assert receive(p, ROW) == ("diverged", None)


def test_missing_never_bootstraps(p):
    absent = p / "absent.sqlite"
    assert receive(p, ROW, register=absent) == ("unavailable", None)
    assert not absent.exists()
