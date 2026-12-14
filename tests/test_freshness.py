from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import pytest

from evaluation.freshness import history, init, mark, provision, read, replace, vote

CASE = ("case", "base", 2)
A = (1, "base", "a", "XYZ")
B = (1, "base", "b", "XYZ")
INC = "original"


@pytest.fixture
def live(tmp_path):
    init(tmp_path)
    provision(tmp_path, CASE, "X")
    paths = dict.fromkeys("JKL", tmp_path)
    assert vote(tmp_path, paths, CASE, "X", INC, A) == "signed"
    return paths


def test_candidate(tmp_path, live):
    args = (tmp_path, live, CASE, "X", INC, INC + "/a")
    for backup in ([], [B]):
        assert replace(*args, backup) == "quarantine"
    assert replace(*args, [A]) == "activated"
    assert replace(*args, [A]) == "retry"
    assert replace(tmp_path, live, CASE, "X", INC + "/a", INC, [A]) == "invalid"
    assert vote(tmp_path, live, CASE, "X", INC, A) == "quarantine"
    assert vote(tmp_path, live, CASE, "X", INC + "/a", B) == "conflict"


def test_swap(tmp_path, live):
    p = tmp_path / "other"
    init(p)
    provision(p, CASE, "X")
    assert vote(p, dict.fromkeys("JKL", p), CASE, "X", INC, B) == "signed"
    assert vote(p, live, CASE, "X", INC, B) == "quarantine"
    assert vote(p, {}, CASE, "X", INC, B) == "unavailable"
    assert history(p, "case", "X", INC) == [list(B)]
    with pytest.raises(ValueError):
        mark(CASE, "X", INC, [A, B])


def test_compete(tmp_path, live):
    gate = Barrier(2)

    def race(name):
        p = tmp_path / name
        init(p)
        gate.wait(timeout=10)
        return replace(p, live, CASE, "X", INC, INC + "/" + name, [A])

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(race, "ab"))
    assert results.count("activated") == 1
    winner = "ab"[results.index("activated")]
    assert read(live, "case", "X") == mark(CASE, "X", INC + "/" + winner, [A])


def test_partial(tmp_path, live):
    child = (2, "a", "child", "XYZ")
    assert vote(tmp_path, {"J": tmp_path}, CASE, "X", INC, child) == "unavailable"
    assert (
        vote(tmp_path, dict.fromkeys("JK", tmp_path), CASE, "X", INC, child) == "signed"
    )
    assert (
        vote(tmp_path, dict.fromkeys("KL", tmp_path), CASE, "X", INC, child)
        == "unavailable"
    )
    assert vote(tmp_path, live, CASE, "X", INC, child) == "retry"
