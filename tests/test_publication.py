from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import pytest

from evaluation import publication as pub
from evaluation.archive_floor import connect, publish, lookup
from evaluation.freshness import mark

CASE = ("case", "base", 2)
ARGS = (CASE, "Y", "original")
A = (1, "base", "a", "XYZ")
B = (2, "a", "b", "XYZ")
C = (2, "a", "c", "XYZ")


@pytest.fixture
def p(tmp_path):
    folder = tmp_path / "trial"
    pub.init(folder)
    publish(folder / "floor.sqlite", *ARGS, [A])
    pub.enqueue(folder, *ARGS, [A, B])
    return folder


def test_committed_before_effect(p, monkeypatch):
    original = pub.deliver

    def observe(folder, identity, target):
        with (
            closing(connect(folder / "floor.sqlite")) as f,
            closing(connect(folder / "sender.sqlite")) as s,
        ):
            assert lookup(f, *ARGS) == target == mark(*ARGS, [A, B])[1:]
            assert s.execute("SELECT ack,done FROM pending").fetchone() == (
                target[1],
                0,
            )
        return original(folder, identity, target)

    monkeypatch.setattr(pub, "deliver", observe)
    assert pub.step(p, *ARGS, cut="delivery") == "released"
    assert pub.step(p, *ARGS) == "duplicate"
    assert pub.step(p, *ARGS) == "complete"


@pytest.mark.parametrize("fault", ["fork", "missing", "invalid_ack", "higher"])
def test_no_release(p, fault):
    path = p / "floor.sqlite"
    if fault == "fork":
        publish(path, *ARGS, [A, C])
    elif fault == "missing":
        with closing(connect(path)) as f, f:
            f.execute("DELETE FROM floors")
    else:
        assert pub.step(p, *ARGS, cut="ack") == "acknowledged"
        if fault == "higher":
            publish(path, *ARGS, [A, B, (3, "b", "d", "XYZ")])
        else:
            with closing(connect(p / "sender.sqlite")) as s, s:
                s.execute("UPDATE pending SET ack='wrong'")
    assert pub.step(p, *ARGS) == ("invalid_ack" if fault == "invalid_ack" else "fenced")
    with closing(connect(p / "receiver.sqlite")) as r:
        assert not r.execute("SELECT * FROM effects").fetchall()


def test_concurrent_resume(p):
    gate = Barrier(2, timeout=10)

    def run(_):
        gate.wait()
        return pub.step(p, *ARGS)

    with ThreadPoolExecutor(2) as pool:
        statuses = list(pool.map(run, range(2)))
    assert statuses.count("released") == 1
    with closing(connect(p / "receiver.sqlite")) as r:
        assert r.execute("SELECT attempts FROM effects").fetchall() == [(1,)]
