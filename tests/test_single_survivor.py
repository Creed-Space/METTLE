import pytest
from evaluation import single_survivor as r
from evaluation.sender_intent_study import stage
from evaluation.epoch_witness import locked

A = ("case", "slot", "original", 1, "head", 0, "ticket", "final", 0)
B = (*A[:7], "cancelled", 1)
OP = r.operation_id(A)


def pair(p, order):
    stage(p, order, [(A, B)])
    r.gate.witness(p, [B])


@pytest.mark.parametrize("order", ["sender_online", "sender_receiver"])
def test_repair_order(tmp_path, order):
    p = tmp_path / "rx"
    pair(p, order)
    assert r.repair(p, OP, cut=True) == "interrupted"
    assert r.gate.restore(p, OP) == "disagreement"
    assert r.repair(p, OP) == "repaired"
    assert r.gate.spend(p, B) == "held"
    assert r.gate.restore(p, OP) == "restored"
    assert r.gate.spend(p, B) == "accepted"
    assert r.gate.spend(p, B) == "retry"


def test_digest_changes_between_steps(tmp_path):
    p = tmp_path / "rx"
    pair(p, "sender_receiver")
    assert r.repair(p, OP) == "repaired"
    with locked(p / "digest.sqlite") as c:
        c.execute(
            "UPDATE latest SET digest=?", (r.gate.fingerprint(r.encode((*B[:8], 2))),)
        )
    assert r.gate.restore(p, OP) == "unverified"
    assert r.gate.spend(p, B) == "held"


def test_terminal_evidence(tmp_path):
    p = tmp_path / "rx"
    pair(p, "sender_online")
    assert r.gate.s.dual.r.receive(p, B) == "accepted"
    assert r.repair(p, OP) == "terminal"
    assert r.gate.restore(p, OP) == "disagreement"


def test_paused(tmp_path):
    p = tmp_path / "rx"
    pair(p, "sender_receiver")
    assert r.gate.s.dual.r.rx.disconnect(p) == "paused"
    assert r.repair(p, OP) == "missing"
