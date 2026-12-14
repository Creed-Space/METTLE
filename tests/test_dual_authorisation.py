from concurrent.futures import ThreadPoolExecutor
import pytest
from evaluation import dual_authorisation as d
from evaluation.revocation_barrier_study import provision
from evaluation.receiver_freshness_study import race

A = ("case", "slot", "original", 1, "head", 0, "ticket", "final", 0)
B = (*A[:7], "cancelled", 1)


def setup_pair(p):
    provision(p, "online", "timely", [(A, B)])
    return dict(issuer=p / "old/issuer.sqlite", evidence=p / "old/evidence.sqlite")


@pytest.mark.parametrize("first", [True, False])
def test_cut(tmp_path, first):
    p = tmp_path / "receiver"
    views = setup_pair(p)
    assert d.update(p, A, B, receiver_first=first, interrupt=True) == "pending"
    assert not d.matches(p, A) and not d.matches(p, B)
    assert d.spend(p, A, **views) in ("below", "obsolete")
    assert d.spend(p, B) in ("ahead", "obsolete")
    assert d.update(p, A, B) == "confirmed"
    assert d.spend(p, B) == "accepted"
    assert d.spend(p, B) == "retry"


@pytest.mark.parametrize("file", ["online.sqlite", "minimum.sqlite"])
def test_missing(tmp_path, file):
    p = tmp_path / "receiver"
    views = setup_pair(p)
    (p / file).rename(p / "missing")
    assert not d.matches(p, A)
    assert d.spend(p, A, **views) == "unavailable"


def test_cancel_final_race(tmp_path):
    with ThreadPoolExecutor(2) as pool:
        for i in range(12):
            p = tmp_path / str(i)
            views = setup_pair(p)

            def spend():
                return d.spend(p, A, **views)

            def cancel():
                return d.update(p, A, B, receiver_first=i % 4 < 2)

            old, status = race(pool, i, spend, cancel)
            if status == "confirmed":
                assert old in ("obsolete", "below")
                assert d.spend(p, B) == "accepted"
            else:
                assert (old, status) == ("accepted", "terminal")
                assert spend() == "retry"
