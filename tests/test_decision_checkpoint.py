from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier
import pytest

from evaluation import grant_witness as grant
from evaluation import recovery_epoch as local
from evaluation.archive_floor import create, publish
from evaluation.decision_checkpoint import decide, enrol
from evaluation.delivery_receipt import readonly

ARGS = (("case", "base", 2), "Y", "original", [(1, "base", "a", "XYZ")], 0, "grant")


@pytest.fixture
def job(tmp_path):
    floor = tmp_path / "floor.sqlite"
    create(floor)
    publish(floor, *ARGS[:4])
    checkpoint = tmp_path / "checkpoint.sqlite"
    folders = [tmp_path / "primary", tmp_path / "alternate"]
    for p in folders:
        witness = p / "witness.sqlite"
        ids = [("case", "Y", "original")]
        local.init(p, ids)
        grant.init(witness, ids)
        assert grant.issue(witness, p, floor, *ARGS) == "prepared"
    enrol(checkpoint, folders[0])
    return checkpoint, folders, floor


@pytest.mark.parametrize("opposed", [True, False])
def test_race(job, opposed):
    path, folders, floor = job
    gate = Barrier(2, timeout=10)

    def compete(i):
        gate.wait()
        return decide(path, folders[i], floor, *ARGS, cancel=opposed and i == 1)

    with ThreadPoolExecutor(2) as pool:
        statuses = list(pool.map(compete, range(2)))
    assert statuses.count("ack") == 1
    assert set(statuses) <= {"ack", "conflict", "diverged", "uncertain"}
    count = 0
    for p in folders:
        with closing(readonly(p / "witness.sqlite")) as c:
            count += c.execute("SELECT count(*) FROM decisions").fetchone()[0]
    assert count == 1


@pytest.mark.parametrize(
    "i,v",
    [
        (0, ("case", "base", 3)),
        (1, "X"),
        (2, "other"),
        (3, [(1, "base", "b", "XYZ")]),
        (4, 1),
        (5, "wrong"),
    ],
)
def test_binding(job, i, v):
    path, folders, floor = job
    args = list(ARGS)
    args[i] = v
    assert decide(path, folders[0], floor, *args, cancel=True) == "unbound"
    assert decide(path, folders[0], floor, *ARGS) == "ack"


def test_claim_is_not_proof(job):
    path, (p, q), floor = job
    assert decide(path, p, floor, *ARGS, cut="claim") == "claim_only"
    for branch in (p, q):
        assert decide(path, branch, floor, *ARGS) == "uncertain"
        assert decide(path, branch, floor, *ARGS, cancel=True) == "conflict"
        with closing(readonly(branch / "receiver.sqlite")) as c:
            assert c.execute("SELECT count(*) FROM effects").fetchone() == (0,)


def test_reconcile_only_from_committed_branch(job):
    path, (p, q), floor = job
    assert decide(path, p, floor, *ARGS, cut="publication") == "unpublished"
    assert decide(path, q, floor, *ARGS) == "uncertain"
    assert decide(path, p, floor, *ARGS) == "ack"
    assert decide(path, q, floor, *ARGS) == "diverged"
    assert decide(path, p, floor, *ARGS, cancel=True) == "conflict"
