from concurrent.futures import ThreadPoolExecutor
from evaluation import receiver_minimum as rx
from evaluation.receiver_freshness_study import race

A = ("key", "slot", "inc", 3, "digest", 0, "ticket", "final", 0)
B = (*A[:7], "cancelled", 1)


def setup_receiver(p):
    rx.gate.provision(p, [B])
    rx.gate.provision(p / "old", [A])
    rx.init(p)
    return dict(issuer=p / "old/issuer.sqlite", evidence=p / "old/evidence.sqlite")


def test_missing_and_first_contact(tmp_path):
    p = tmp_path / "rx"
    old = setup_receiver(p)
    assert rx.receive(p, A, **old) == "unknown"
    assert rx.receive(p, B) == "unknown"
    assert rx.sync(p, B) == "retained"
    assert rx.receive(p, A, **old) == "below"
    (p / "minimum.sqlite").rename(p / "saved")
    assert rx.receive(p, B) == "unavailable"
    assert not (p / "minimum.sqlite").exists()


def test_crash_and_monotonicity(tmp_path):
    p = tmp_path / "rx"
    old = setup_receiver(p)
    assert rx.sync(p, A) == "retained"
    assert rx.receive(p, B) == "ahead"
    assert rx.disconnect(p) == "paused"
    assert rx.sync(p, B, cut="commit") == "interrupted"
    assert rx.receive(p, A, **old) == "paused"
    assert rx.sync(p, B, cut="ack") == "ack_lost"
    assert rx.sync(p, B) == "retained"
    assert rx.sync(p, A) == "below"
    fork = (*B[:6], "other", *B[7:])
    assert rx.sync(p, fork) == rx.receive(p, fork) == "fork"
    assert rx.receive(p, B, **old) == "stale"
    assert rx.receive(p, B) == "accepted"
    assert rx.receive(p, B) == "retry"


def test_cancel_vs_final(tmp_path):
    with ThreadPoolExecutor(2) as pool:
        for i in range(14):
            p = tmp_path / str(i)
            old = setup_receiver(p)
            assert rx.sync(p, A) == "retained"

            def spend():
                return rx.receive(p, A, **old)

            def revoke():
                return rx.sync(p, B)

            if i == 0:
                result = [spend(), revoke()]
            elif i == 1:
                rev = revoke()
                result = [spend(), rev]
            else:
                result = race(pool, i, spend, revoke)
            assert result in (["accepted", "terminal"], ["below", "retained"])
            if result[0] == "below":
                assert rx.receive(p, B) == "accepted"
            else:
                assert spend() == "retry"
