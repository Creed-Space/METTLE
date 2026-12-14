from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier

import pytest

from evaluation import grant_witness as grant
from evaluation import recovery_epoch as local
from evaluation import uncertain_claim as protocol
from evaluation.archive_floor import create, publish, connect
from evaluation.decision_checkpoint import decide, enrol

ARGS = (
    ("case", "base", 2),
    "Y",
    "original",
    [(1, "base", "a", "XYZ")],
    0,
    "ticket",
    "final",
)


@pytest.fixture
def job(tmp_path):
    floor = tmp_path / "floor.sqlite"
    create(floor)
    publish(floor, *ARGS[:4])
    protocol.init(tmp_path, [protocol.binding(*ARGS)])
    p = tmp_path / "local"
    ids = [("case", "Y", "original")]
    local.init(p, ids)
    grant.init(p / "witness.sqlite", ids)
    assert grant.issue(p / "witness.sqlite", p, floor, *ARGS[:-1]) == "prepared"
    enrol(p / "checkpoint.sqlite", p)
    assert (
        decide(p / "checkpoint.sqlite", p, floor, *ARGS[:-1], cut="claim")
        == "claim_only"
    )
    return tmp_path, p, floor, ARGS


def test_no_timeout_or_missing_proof(job):
    assert protocol.transition(*job, "assign") == "no_proof"
    assert protocol.transition(*job, "execute", 1) == "revoked"
    assert protocol.transition(*job, "fence") == "proved"
    assert protocol.transition(*job, "execute", 0) == "revoked"
    with closing(connect(job[0] / "authority.sqlite")) as c, c:
        c.execute("DELETE FROM fences")
    assert protocol.transition(*job, "assign") == "inconsistent"
    assert protocol.resolve(*job) == "inconsistent"


@pytest.mark.parametrize(
    "index,value",
    [
        (0, ("case", "base", 3)),
        (1, "X"),
        (2, "retired"),
        (3, [(1, "base", "b", "XYZ")]),
        (4, 1),
        (5, "wrong"),
        (6, "cancelled"),
    ],
)
def test_binding(job, index, value):
    args = list(ARGS)
    args[index] = value
    assert protocol.resolve(*job[:3], args) == "unverified"
    assert protocol.transition(*job, "execute") == "executed"


def test_conflicting_outcome(job):
    assert protocol.transition(*job, "execute") == "executed"
    with closing(connect(job[0] / "outcomes.sqlite")) as c, c:
        c.execute("UPDATE outcomes SET action='cancelled'")
    assert protocol.resolve(*job) == "inconsistent"
    with closing(connect(job[1] / "checkpoint.sqlite")) as c:
        assert c.execute("SELECT confirmed FROM checkpoints").fetchone() == (0,)


def test_two_resolvers(job):
    barrier = Barrier(2, timeout=10)

    def run(_):
        barrier.wait()
        return protocol.resolve(*job)

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(run, range(2))) == ["confirmed", "confirmed"]
    assert protocol.transition(*job, "execute", 0) == "revoked"
    with closing(connect(job[0] / "outcomes.sqlite")) as c:
        assert c.execute("SELECT attempt FROM outcomes").fetchall() == [(1,)]
