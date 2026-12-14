from contextlib import closing

import pytest
from evaluation import grant_witness as w
from evaluation import recovery_epoch as local
from evaluation.archive_floor import create, publish
from evaluation.delivery_receipt import readonly
from evaluation.epoch_witness import advance

CASE = ("case", "base", 2)
ID = ("case", "Y", "original")
ARGS = (CASE, "Y", "original", [(1, "base", "a", "XYZ")], 0, "ticket")


@pytest.fixture
def job(tmp_path):
    p = tmp_path / "local"
    path = tmp_path / "witness.sqlite"
    floor = tmp_path / "floor.sqlite"
    create(floor)
    publish(floor, *ARGS[:4])
    local.init(p, [ID])
    w.init(path, [ID])
    assert w.issue(path, p, floor, *ARGS) == "prepared"
    return path, p, floor


@pytest.mark.parametrize(
    "index,value",
    [
        (0, ("case", "base", 3)),
        (1, "X"),
        (2, "retired"),
        (3, [(1, "base", "fork", "XYZ")]),
        (4, 1),
        (5, "replacement"),
    ],
)
def test_bound_fields(job, index, value):
    bad = list(ARGS)
    bad[index] = value
    assert w.decide(*job, *bad, cancel=True) == "unwitnessed"
    assert w.decide(*job, *ARGS) == "final"


def test_fence(job):
    path, p, _ = job
    assert advance(path, p, ID, 0) == "fenced"
    assert w.decide(*job, *ARGS) == "stale"


@pytest.mark.parametrize("cancel", [True, False])
def test_terminal_replay(job, cancel):
    assert w.decide(*job, *ARGS, cancel=cancel, cut="ack") == "ack_lost"
    assert w.decide(*job, *ARGS, cancel=not cancel) == "conflict"
    assert w.issue(*job, *ARGS[:-1], "new") == "terminal"
    assert w.decide(*job, *ARGS, cancel=cancel) == "retry"
    with closing(readonly(job[0])) as c:
        assert c.execute("SELECT count(*) FROM decisions").fetchone() == (1,)


def test_rejected_publisher_leaves_no_decision(job, tmp_path):
    floor = tmp_path / "other.sqlite"
    create(floor)
    path, p, _ = job
    assert w.decide(path, p, floor, *ARGS) == "fenced"
    assert w.decide(path, p, floor, *ARGS, cancel=True) == "cancelled"


def test_no_bootstrap(job, tmp_path):
    _, p, floor = job
    empty = tmp_path / "absent.sqlite"
    assert w.decide(empty, p, floor, *ARGS) == "unavailable"
    assert not empty.exists()
