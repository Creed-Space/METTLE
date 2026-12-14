from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier, Event

import pytest
from evaluation import epoch_witness as w
from evaluation.archive_floor import create, publish, connect

IDENTITY = ("case", "Y", "original")
ARGS = (("case", "genesis", 2), "Y", "original", [(1, "genesis", "vote", "XYZ")])


@pytest.fixture
def setup(tmp_path):
    p = tmp_path / "authority"
    floor = tmp_path / "floor.sqlite"
    witness = tmp_path / "witness.sqlite"
    create(floor)
    publish(floor, *ARGS)
    w.local.init(p, [IDENTITY])
    w.init(witness, [IDENTITY])
    assert w.authorise(witness, p, floor, *ARGS, 0, "initial") == "prepared"
    return witness, p, floor


def test_concurrent_advance(setup):
    witness, p, floor = setup
    barrier = Barrier(2, timeout=10)

    def compete(_):
        barrier.wait()
        return w.advance(witness, p, IDENTITY, 0)

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(compete, range(2))) == ["fenced", "stale"]
    assert w.advance(witness, p, IDENTITY, 0) == "stale"
    assert w.state(p, IDENTITY) == (1, "recovering")
    assert w.finish(witness, p, floor, *ARGS, 0, "initial") == "stale"
    with closing(connect(witness)) as c:
        assert w.tip(c, IDENTITY) == 1


def test_interruption_boundaries(setup):
    witness, p, floor = setup
    assert w.advance(witness, p, IDENTITY, 0, cut="uncommitted") == "aborted"
    with closing(connect(witness)) as c:
        assert w.tip(c, IDENTITY) == 0
    assert w.advance(witness, p, IDENTITY, 0, cut="published") == "ack_lost"
    assert w.authorise(witness, p, floor, *ARGS, 0, "other") == "mismatch"
    assert w.finish(witness, p, floor, *ARGS, 0, "initial") == "mismatch"
    assert w.advance(witness, p, IDENTITY, 0) == "fenced"


def test_gap_or_wrong_scope(setup):
    witness, p, floor = setup
    with closing(connect(witness)) as c, c:
        c.execute("INSERT INTO history VALUES ('case','Y','original',2)")
    assert w.finish(witness, p, floor, *ARGS, 0, "initial") == "missing"
    assert w.advance(witness, p, IDENTITY, 0) == "missing"
    assert w.advance(witness, p, ("case", "Y", "retired"), 0) == "missing"


@pytest.mark.parametrize("first", ["finish", "advance"])
def test_fence_serialisation(setup, monkeypatch, first):
    witness, p, floor = setup
    arrived = Event()
    held = Event()
    original = getattr(w.local, first)

    def paused(*args, **kwargs):
        held.set()
        assert arrived.wait(10)
        return original(*args, **kwargs)

    monkeypatch.setattr(w.local, first, paused)

    def invoke(op):
        if op != first:
            assert held.wait(10)
            arrived.set()
        if op == "finish":
            return w.finish(witness, p, floor, *ARGS, 0, "initial")
        return w.advance(witness, p, IDENTITY, 0)

    with ThreadPoolExecutor(2) as pool:
        final, fence = pool.map(invoke, ["finish", "advance"])
    assert fence == "fenced"
    assert final == ("finalised" if first == "finish" else "stale")
