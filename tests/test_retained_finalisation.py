from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier

import pytest
from evaluation.archive_floor import connect, create, publish
from evaluation.retained_finalisation import finish, init, reserve

ARGS = (("test", "base", 2), "Y", "original", [(1, "base", "a", "XYZ")])


@pytest.fixture
def job(tmp_path):
    p = tmp_path / "trial"
    init(p)
    floor = tmp_path / "floor.sqlite"
    create(floor)
    publish(floor, *ARGS)
    assert reserve(p / "archive.sqlite", floor, *ARGS) == "prepared"
    return p, floor


def test_cancel_race(job):
    p, floor = job
    barrier = Barrier(2, timeout=10)

    def race(cancel):
        barrier.wait()
        return finish(p, floor, *ARGS, cancel=cancel)

    with ThreadPoolExecutor(2) as pool:
        result = list(pool.map(race, [False, True]))
    assert result in (["finalised", "retry"], ["held", "cancelled"])
    assert finish(p, floor, *ARGS) == ("retry" if result[0] == "finalised" else "held")


@pytest.mark.parametrize("lost", ["effect", "receipt", "reservation"])
def test_one_sided_loss(job, lost):
    p, floor = job
    assert finish(p, floor, *ARGS) == "finalised"
    path, table = {
        "effect": ("receiver", "effects"),
        "receipt": ("archive", "deliveries"),
        "reservation": ("archive", "reservations"),
    }[lost]
    with closing(connect(p / (path + ".sqlite"))) as c, c:
        c.execute("DELETE FROM " + table)
    assert finish(p, floor, *ARGS) == "inconsistent"
    with closing(connect(p / (path + ".sqlite"))) as c:
        assert c.execute("SELECT count(*) FROM " + table).fetchone() == (0,)


def test_fork_and_replay(job):
    p, floor = job
    alternate = p / "other.sqlite"
    create(alternate)
    rival = (*ARGS[:3], [(1, "base", "b", "XYZ")])
    publish(alternate, *rival)
    assert reserve(p / "archive.sqlite", alternate, *rival) == "conflict"
    assert finish(p, alternate, *rival) == "conflict"
    assert finish(p, floor, *ARGS) == "finalised"
    assert reserve(p / "archive.sqlite", floor, *ARGS) == "final"


def test_retention_outage_at_commit(job, tmp_path):
    _, floor = job
    p = tmp_path / "isolated"
    p.mkdir()
    import sqlite3

    with closing(sqlite3.connect(p / "receiver.sqlite")):
        pass
    assert finish(p, floor, *ARGS) == "unavailable"
    assert not (p / "archive.sqlite").exists()
