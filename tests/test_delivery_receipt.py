from contextlib import closing
import sqlite3

import pytest

from evaluation import delivery_receipt as dr
from evaluation.archive_floor import publish
from evaluation.publication import init, deliver
from evaluation.freshness import mark

CASE = ("case", "genesis", 2)
ARGS = (CASE, "Y", "original")
IDENTITY = ("case", "Y", "original")
A = (1, "genesis", "a", "XYZ")
B = (2, "a", "b", "XYZ")
C = (2, "a", "c", "XYZ")


@pytest.fixture
def files(tmp_path):
    p = tmp_path / "live"
    init(p)
    publish(p / "floor.sqlite", *ARGS, [A])
    archive = tmp_path / "archive.sqlite"
    dr.create(archive)
    return p, archive


def test_unknown_is_not_clearance(files):
    p, archive = files
    assert dr.retain(archive, p / "receiver.sqlite", *ARGS) == "empty"
    assert dr.recover(p / "floor.sqlite", archive, p, *ARGS, [A]) == "unknown"
    deliver(p, ("case", "Y", "retired"), mark(*ARGS, [A])[1:])
    assert dr.retain(archive, p / "receiver.sqlite", *ARGS) == "empty"
    missing = p / "absent"
    assert dr.recover(p / "floor.sqlite", missing, p, *ARGS, [A]) == "unavailable"
    assert not missing.exists()


def test_conflict_rejects_whole_export(files, tmp_path):
    p, archive = files
    deliver(p, IDENTITY, mark(*ARGS, [A, B])[1:])
    assert dr.retain(archive, p / "receiver.sqlite", *ARGS) == "retained"
    assert dr.retain(archive, p / "receiver.sqlite", *ARGS) == "retry"
    other = tmp_path / "other"
    init(other)
    for log in ([A], [A, C]):
        deliver(other, IDENTITY, mark(*ARGS, log)[1:])
    assert dr.retain(archive, other / "receiver.sqlite", *ARGS) == "conflict"
    with closing(dr.readonly(archive)) as c:
        assert c.execute("SELECT n,head FROM deliveries").fetchall() == [
            mark(*ARGS, [A, B])[1:]
        ]


def test_snapshots_pinned_through_repair(files, monkeypatch):
    p, archive = files
    floor = p / "floor.sqlite"
    deliver(p, IDENTITY, mark(*ARGS, [A])[1:])
    dr.retain(archive, p / "receiver.sqlite", *ARGS)

    def probe(*args):
        for path in (archive, floor):
            with closing(sqlite3.connect(path, timeout=0)) as c:
                with pytest.raises(sqlite3.OperationalError, match="locked"):
                    c.execute("BEGIN EXCLUSIVE")
        return "checked"

    monkeypatch.setattr(dr, "repair", probe)
    assert dr.recover(floor, archive, p, *ARGS, [A]) == "checked"
    assert publish(floor, *ARGS, [A, B]) == "published"
    assert dr.recover(floor, archive, p, *ARGS, [A]) == "publisher_position"
