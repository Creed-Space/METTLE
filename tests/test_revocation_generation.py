from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from evaluation import grant_witness as grant
from evaluation import recovery_epoch as local
from evaluation import revocation_generation as rg
from evaluation.archive_floor import create, publish, connect
from evaluation.decision_checkpoint import decide, enrol
from evaluation.uncertain_claim import binding, init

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
    init(tmp_path, [binding(*ARGS)])
    rg.enrol(tmp_path)
    p = tmp_path / "branch"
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


def test_publish_then_prove_then_assign(job):
    step = rg.transition
    assert step(*job, "assign") == "no_proof"
    assert step(*job, "fence") == "published"
    for op, attempt in (("assign", 1), ("execute", 0), ("execute", 1)):
        assert step(*job, op, attempt) == "mismatch"
    assert step(*job, "fence") == "proved"
    assert step(*job, "execute", 1) == "revoked"
    assert step(*job, "assign") == "assigned"
    assert step(*job, "execute", 0) == "revoked"
    assert step(*job, "execute", 1) == "executed"
    assert rg.resolve(*job) == "confirmed"


@pytest.mark.parametrize(
    "change",
    [
        "DELETE FROM generations",
        "UPDATE generations SET action='cancelled'",
        "UPDATE generations SET ticket='another'",
        "UPDATE generations SET head='fork'",
        "UPDATE generations SET epoch=2",
        "UPDATE generations SET g=7",
    ],
)
def test_missing_or_conflicting_evidence(job, change):
    with closing(connect(job[0] / "outcomes.sqlite")) as c, c:
        c.execute(change)
    for op in ("execute", "assign", "fence"):
        assert rg.transition(*job, op) in ("unverified", "mismatch", "inconsistent")
    with closing(connect(job[0] / "authority.sqlite")) as c:
        assert c.execute("SELECT attempt,state FROM permits").fetchone() == (0, "open")


def test_proof_required_even_when_generations_match(job):
    assert rg.transition(*job, "fence") == "published"
    assert rg.transition(*job, "fence") == "proved"
    with closing(connect(job[0] / "authority.sqlite")) as c, c:
        c.execute("DELETE FROM fences")
    assert rg.transition(*job, "assign") == "inconsistent"
    assert rg.transition(*job, "execute", 1) == "inconsistent"


def test_conflict_after_completion(job):
    assert rg.resolve(*job) == "confirmed"
    with closing(connect(job[0] / "outcomes.sqlite")) as c, c:
        c.execute("UPDATE outcomes SET attempt=0")
    assert rg.transition(*job, "assign") == "inconsistent"
    assert rg.transition(*job, "execute", 0) == "inconsistent"


def test_competing_resolvers(job):
    gate = Barrier(2, timeout=10)

    def run(_):
        gate.wait()
        return rg.resolve(*job)

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(run, range(2))) == ["confirmed", "confirmed"]
    with closing(connect(job[0] / "outcomes.sqlite")) as c:
        assert c.execute("SELECT attempt FROM outcomes").fetchall() == [(1,)]
