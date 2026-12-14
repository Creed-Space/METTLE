from concurrent.futures import ThreadPoolExecutor
from evaluation import revocation_barrier as r
from evaluation.receiver_freshness_study import race

A = ("case", "slot", "original", 1, "head", 0, "ticket", "final", 0)
B = (*A[:7], "cancelled", 1)


def test_old_confirmation():
    assert not r.confirmed(r.encode(A), B)
    assert not r.confirmed(r.encode((*B[:6], "other", *B[7:])), B)


def test_online_cancel_race(tmp_path):
    with ThreadPoolExecutor(2) as pool:
        for i in range(14):
            p = tmp_path / str(i)
            r.rx.gate.provision(p, [A])
            r.enrol(p, [A])

            def spend():
                return r.spend(p, "online", A)

            def revoke():
                return r.advance(p, A, B)

            if i == 0:
                result = [spend(), revoke()]
            elif i == 1:
                status = revoke()
                result = [spend(), status]
            else:
                result = race(pool, i, spend, revoke)
            assert result in (["accepted", "terminal"], ["obsolete", "retained"])
            if result[0] == "obsolete":
                assert r.advance(p, A, B) == "retained"
                assert spend() == "obsolete"
            else:
                assert spend() == "retry"


def test_missing_authority(tmp_path):
    p = tmp_path / "receiver"
    r.rx.gate.provision(p, [A])
    assert r.spend(p, "online", A) == "unavailable"
    assert r.advance(p, A, B) == "unavailable"
