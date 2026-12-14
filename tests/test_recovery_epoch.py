from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, closing
from threading import Event

import pytest
from evaluation import recovery_epoch as ep
from evaluation.archive_floor import create, publish
from evaluation.delivery_receipt import readonly
from evaluation.freshness import mark

CASE = ("case", "genesis", 2)
IDENTITY = ("case", "Y", "original")
A = (1, "genesis", "a", "XYZ")
ARGS = (CASE, "Y", "original", [A])


@pytest.fixture
def setup(tmp_path):
    p = tmp_path / "receiver"
    floor = tmp_path / "floor.sqlite"
    ep.init(p, [IDENTITY])
    create(floor)
    publish(floor, *ARGS)
    assert ep.authorise(p, floor, *ARGS, 0, "t") == "prepared"
    return p, floor


@pytest.mark.parametrize("finish_first", [False, True])
def test_serialisation(setup, monkeypatch, finish_first):
    p, floor = setup
    locked = Event()
    arrived = Event()
    transaction = ep.transaction

    @contextmanager
    def ordered(path, receiver=False):
        if receiver != finish_first:
            assert locked.wait(10)
            arrived.set()
        with transaction(path, receiver) as c:
            if receiver == finish_first:
                locked.set()
                assert arrived.wait(10)
            yield c

    monkeypatch.setattr(ep, "transaction", ordered)
    with ThreadPoolExecutor(2) as pool:
        final = pool.submit(ep.finish, p, floor, *ARGS, 0, "t")
        recovery = pool.submit(ep.advance, p, IDENTITY, 0)
        assert recovery.result() == "fenced"
        assert final.result() == ("finalised" if finish_first else "stale")
    assert ep.finish(p, floor, *ARGS, 0, "t") == ("retry" if finish_first else "stale")
    with closing(readonly(p / "archive.sqlite")) as c:
        assert ep.current(c, IDENTITY) == (1, "recovering")
        assert c.execute("SELECT count(*) FROM deliveries").fetchone() == (
            int(finish_first),
        )


def test_invalidation_rolls_back_as_unit(setup):
    p, floor = setup
    assert ep.advance(p, IDENTITY, 0, cut=True) == "interrupted"
    with closing(readonly(p / "archive.sqlite")) as c:
        assert ep.current(c, IDENTITY) == (0, "active")
        assert c.execute("SELECT state FROM grants").fetchone() == ("prepared",)
    assert ep.advance(p, IDENTITY, 0) == "fenced"
    assert ep.finish(p, floor, *ARGS, 0, "t") == "stale"


def test_failed_restore_cannot_reopen(setup, tmp_path):
    p, floor = setup
    assert ep.advance(p, IDENTITY, 0) == "fenced"
    assert ep.restore(p, tmp_path, floor, *ARGS, 1) == "unknown"
    assert ep.authorise(p, floor, *ARGS, 1, "replacement") == "stale"
    assert ep.finish(p, floor, *ARGS, 1, "t") == "unknown"
    assert ep.advance(p, IDENTITY, 1) == "stale"
    assert ep.restore(p, tmp_path, floor, *ARGS, 0) == "stale"


def test_preserve_receipt_against_fork(setup, tmp_path):
    p, floor = setup
    assert ep.finish(p, floor, *ARGS, 0, "t") == "finalised"
    rival = tmp_path / "rival.sqlite"
    create(rival)
    fork = [(1, "genesis", "x", "XYZ"), (2, "x", "y", "XYZ")]
    publish(rival, *ARGS[:3], fork)
    assert ep.authorise(p, rival, *ARGS[:3], fork, 0, "other") == "fork"
    with closing(readonly(p / "archive.sqlite")) as c:
        assert c.execute("SELECT head FROM deliveries").fetchone() == (mark(*ARGS)[2],)
