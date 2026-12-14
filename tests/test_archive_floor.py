from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import sqlite3
from threading import Barrier

import pytest
from evaluation import archive_floor as af

CASE = ("case", "base", 2)
A = (1, "base", "a", "XYZ")
B = (1, "base", "b", "XYZ")
C = (2, "a", "c", "XYZ")
D = (2, "a", "d", "XYZ")
ARGS = (CASE, "Y", "original")


@pytest.fixture
def anchor(tmp_path):
    path = tmp_path / "minimum.sqlite"
    af.create(path)
    assert af.publish(path, *ARGS, [A]) == "published"
    return path


def test_conflicting_publishers(anchor):
    gate = Barrier(2, timeout=10)

    def advance(entry):
        gate.wait()
        return af.publish(anchor, *ARGS, [A, entry])

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(advance, [C, D]))
    assert sorted(results) == ["published", "rejected"]
    assert af.publish(anchor, *ARGS, [A]) == "rejected"
    assert af.publish(anchor, *ARGS, [A, (C, D)[results.index("published")]]) == "retry"


def test_scope(anchor, tmp_path):
    assert af.recover(anchor, tmp_path, CASE, "X", "original", [A]) == "missing"
    assert af.recover(anchor, tmp_path, CASE, "Y", "other", [A]) == "missing"
    assert af.recover(anchor, tmp_path, *ARGS, [B]) == "fork"
    assert af.recover(anchor, tmp_path, *ARGS, []) == "below_floor"
    assert (
        af.recover(anchor, tmp_path, ("case", "base", 3), "Y", "original", [A])
        == "fork"
    )
    absent = tmp_path / "missing.sqlite"
    assert af.recover(absent, tmp_path, *ARGS, [A]) == "unavailable"
    assert not absent.exists()


def test_publisher_excluded_through_repair(anchor, tmp_path, monkeypatch):
    def probe(*args):
        with closing(sqlite3.connect(anchor, timeout=0)) as other:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                other.execute("BEGIN IMMEDIATE")
        return "checked"

    monkeypatch.setattr(af, "repair", probe)
    assert af.recover(anchor, tmp_path, *ARGS, [A]) == "checked"
    assert af.publish(anchor, *ARGS, [A, C]) == "published"
    assert af.recover(anchor, tmp_path, *ARGS, [A]) == "below_floor"
