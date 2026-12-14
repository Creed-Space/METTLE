from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from evaluation.freshness import history, init, mark, provision, read
from evaluation.preflight import vote
from evaluation.unanimous import record

CASE = ("case", "base", 2)
A = (1, "base", "a", "XYZ")
B = (1, "base", "b", "XYZ")
INC = "original"


@pytest.mark.parametrize("atomic", [False, True])
def test_competing_complete_writers(tmp_path, atomic):
    p, q = tmp_path / "p", tmp_path / "q"
    for folder in (p, q):
        init(folder)
        provision(folder, CASE, "X")
    paths = dict.fromkeys("JKL", p)
    barrier = Barrier(2, timeout=10)

    def race(pair):
        folder, entry = pair
        return vote(
            folder,
            paths,
            CASE,
            "X",
            INC,
            entry,
            atomic=atomic,
            after_check=barrier.wait,
        )

    with ThreadPoolExecutor(2) as pool:
        status = list(pool.map(race, [(p, A), (q, B)]))
    assert sorted(status) == ["fenced", "signed"]
    winner = status.index("signed")
    assert read(paths, "case", "X") == mark(CASE, "X", INC, [(A, B)[winner]])
    assert history((q, p)[winner], "case", "X", INC) == []


@pytest.mark.parametrize("cut", [1, 2, 3])
def test_abort(tmp_path, cut):
    init(tmp_path)
    provision(tmp_path, CASE, "X")
    paths = dict.fromkeys("JKL", tmp_path)
    assert (
        vote(tmp_path, paths, CASE, "X", INC, B, atomic=True, cut=cut) == "interrupted"
    )
    assert history(tmp_path, "case", "X", INC) == []
    assert vote(tmp_path, paths, CASE, "X", INC, A, atomic=True) == "signed"
    pair = dict.fromkeys("JK", tmp_path)
    assert vote(tmp_path, pair, CASE, "X", INC, A, atomic=True) == "retry"
    assert vote(tmp_path, pair, CASE, "X", INC, B, atomic=True) == "conflict"


def test_revalidate(tmp_path):
    init(tmp_path)
    provision(tmp_path, CASE, "X")

    def change():
        assert record(
            tmp_path,
            "L",
            "case",
            "X",
            mark(CASE, "X", INC, []),
            mark(CASE, "X", INC, [A]),
        )

    paths = dict.fromkeys("JKL", tmp_path)
    assert (
        vote(tmp_path, paths, CASE, "X", INC, B, atomic=True, after_check=change)
        == "fenced"
    )
    assert vote(tmp_path, paths, CASE, "X", INC, A, atomic=True) == "signed"
