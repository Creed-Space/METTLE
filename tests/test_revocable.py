from contextlib import closing
from dataclasses import replace
import sqlite3
import pytest
from evaluation.revocable import LEDGER, CACHE, publish, read, refresh, use, valid


@pytest.fixture
def pair():
    with (
        closing(sqlite3.connect(":memory:")) as a,
        closing(sqlite3.connect(":memory:")) as b,
    ):
        a.executescript(LEDGER)
        b.executescript(CACHE)
        yield a, b


def test_same_token_new_revision_and_binding(pair):
    a, b = pair
    old = publish(a, "a", "t")
    fresh = publish(a, "a", "t")
    for view in (old, replace(fresh, token="x"), replace(fresh, rev=3), None):
        assert use(a, "a", view, "1") == "held"
    assert use(a, "other", fresh, "1") == "held"
    assert use(a, "a", fresh, "1") == "used"
    assert use(a, "a", fresh, "1") == "duplicate"
    assert use(a, "a", fresh, "2") == "used"
    assert use(a, "a", publish(a, "a", "t"), "1") == "held"


def test_withdrawal_is_sticky(pair):
    a, b = pair
    old = publish(a, "a", "t")
    assert refresh(b, old) and valid(a, old)
    stop = publish(a, "a")
    assert not valid(a, old) and read(b, "a", True) == old
    assert use(a, "a", old, "1") == "held"
    assert refresh(b, stop)
    assert not refresh(b, old)
    assert publish(a, "a", "t") == stop
    assert use(a, "a", stop, "2") == "held"


def test_rollback_before_withdrawal(pair):
    a, b = pair
    view = publish(a, "a", "t")
    a.execute(
        "CREATE TRIGGER fail AFTER INSERT ON ledger BEGIN SELECT RAISE(ABORT,'stop'); END"
    )
    with pytest.raises(sqlite3.IntegrityError):
        use(a, "a", view, "1")
    a.execute("DROP TRIGGER fail")
    publish(a, "a")
    assert use(a, "a", view, "1") == "held"
    assert not a.execute("select * from ledger where op='use'").fetchall()


def test_no_authority_from_earlier_success(pair):
    a, b = pair
    view = publish(a, "a", "t")
    assert use(a, "a", view, "1") == "used"
    publish(a, "a")
    assert use(a, "a", view, "1") == "held"
    assert use(a, "a", view, "2") == "held"
