from contextlib import closing
import pytest
from evaluation.freshness import init, provision, history, db
from evaluation.unanimous import vote

CASE = ("test", "genesis", 2)
A = (1, "genesis", "A", "XYZ")
B = (1, "genesis", "B", "XYZ")
INC = "original"


def fixture(p):
    init(p)
    provision(p, CASE, "X")
    return dict.fromkeys("JKL", p)


@pytest.mark.parametrize("cut", [1, 2, 3])
def test_unfinished(tmp_path, cut):
    paths = fixture(tmp_path)
    pair = dict.fromkeys("JK", tmp_path)
    args = (CASE, "X", INC, A)
    assert vote(tmp_path, paths, *args, cut) == "interrupted"
    assert vote(tmp_path, pair, *args) not in ("signed", "retry")
    assert history(tmp_path, "test", "X", INC) == []
    assert vote(tmp_path, paths, *args) == "signed"
    assert vote(tmp_path, pair, *args) == "retry"
    for node in paths:
        with closing(db(tmp_path, node)) as c:
            assert c.execute(
                "SELECT COUNT(*) FROM transitions WHERE n=1"
            ).fetchone() == (1,)


@pytest.mark.parametrize("survivor", list("JKL"))
def test_surviving_store(tmp_path, survivor):
    live = fixture(tmp_path)
    restored = tmp_path / "before"
    route = fixture(restored)
    route[survivor] = tmp_path
    assert vote(tmp_path, live, CASE, "X", INC, A) == "signed"
    assert vote(restored, route, CASE, "X", INC, B) == "fenced"
    assert history(restored, "test", "X", INC) == []
    # With a late dissenting store the rejected proposal leaves partial writes.
    status = vote(restored, route, CASE, "X", INC, A)
    assert status == {"J": "signed", "K": "unavailable", "L": "quarantine"}[survivor]


def test_missing_row(tmp_path):
    paths = fixture(tmp_path)
    with closing(db(tmp_path, "L")) as c, c:
        c.execute("DELETE FROM marks")
    assert vote(tmp_path, paths, CASE, "X", INC, A) == "fenced"
    assert vote(tmp_path, paths, CASE, "X", INC, A) == "fenced"
    assert history(tmp_path, "test", "X", INC) == []
