from evaluation import paired_histories as h
from evaluation.release_minimum_study import prepare
from evaluation.epoch_witness import locked

A = ("case", "slot", "original", 1, "head", 0, "ticket", "final", 0)
B = (*A[:7], "cancelled", 1)


def test_same_generation_is_not_identity():
    fork = (*B[:6], "fork", *B[7:])
    assert h.policies(B, fork)["generation"]
    assert not h.policies(B, fork)["binding"]
    assert not h.policies(B, None)["binding"]
    assert not h.policies(B, (*B[:8], 2))["generation"]
    assert h.policies(B, B)["binding"]


def test_observation_sensitivity(tmp_path):
    p = tmp_path / "rx"
    prepare(p, "sender_online", "reset", [(A, B)])
    original = h.observation(p, B, "same")
    assert h.observation(p, B, "different") != original
    with locked(p / "advanced_fresh.sqlite") as c:
        c.execute("UPDATE current SET binding=?", (h.encode(B),))
    assert h.observation(p, B, "same") == original
    with locked(p / "release/minimum.sqlite") as c:
        c.execute("UPDATE minimum SET paused=1")
    assert h.observation(p, B, "same") != original
