from concurrent.futures import ThreadPoolExecutor
from evaluation import sender_intent as s
from evaluation.receiver_freshness_study import race
from evaluation.revocation_barrier_study import provision

A = ("case", "slot", "original", 1, "head", 0, "ticket", "final", 0)
B = (*A[:7], "cancelled", 1)


def pair(p):
    provision(p, "online", "timely", [(A, B)])
    s.init(p, [A])
    return dict(issuer=p / "old/issuer.sqlite", evidence=p / "old/evidence.sqlite")


def test_durable_before_dispatch(tmp_path):
    p = tmp_path / "rx"
    views = pair(p)
    op = s.operation_id(A)
    assert s.record(p, A, B, cut="commit") == "interrupted"
    assert s.dispatch(p, op) == "original"
    assert s.record(p, A, B, cut="ack") == "ack_lost"
    assert s.spend(p, A, **views) == "mismatch"
    assert s.spend(p, B) == "obsolete"
    assert s.record(p, A, B) == "retained"
    assert s.record(p, A, (*B[:7], "final", 1)) == "conflict"
    assert s.dispatch(p, op) == "confirmed"
    assert s.spend(p, B) == "accepted"
    assert s.spend(p, B) == "retry"


def test_missing_store(tmp_path):
    p = tmp_path / "rx"
    views = pair(p)
    (p / "intent.sqlite").rename(p / "offline")
    assert (
        s.record(p, A, B)
        == s.dispatch(p, s.operation_id(A))
        == s.spend(p, A, **views)
        == "unavailable"
    )
    assert not (p / "intent.sqlite").exists()


def test_cancellation_race(tmp_path):
    with ThreadPoolExecutor(2) as pool:
        for i in range(12):
            p = tmp_path / str(i)
            views = pair(p)

            def old():
                return s.spend(p, A, **views)

            def cancel():
                return s.record(p, A, B)

            result = race(pool, i, old, cancel)
            assert result in (["accepted", "terminal"], ["mismatch", "retained"])
            if result[1] == "retained":
                assert s.dispatch(p, s.operation_id(A)) == "confirmed"
                assert s.spend(p, B) == "accepted"
            else:
                assert old() == "retry"
