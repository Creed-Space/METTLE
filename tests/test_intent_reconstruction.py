from evaluation import intent_reconstruction as g
from evaluation.sender_intent_study import stage
from evaluation.epoch_witness import locked

A = ("case", "slot", "original", 1, "head", 0, "ticket", "final", 0)
B = (*A[:7], "cancelled", 1)
OP = g.s.operation_id(A)


def setup_pair(p):
    stage(p, "sender_reset", [(A, B)])
    g.witness(p, [B])


def test_cut_and_recheck(tmp_path):
    p = tmp_path / "rx"
    setup_pair(p)
    assert g.restore(p, OP, cut=True) == "interrupted"
    assert g.spend(p, B) == "held"
    assert g.restore(p, OP) == "restored"
    assert g.restore(p, OP) == "retained"
    with locked(p / "digest.sqlite") as c:
        c.execute(
            "UPDATE latest SET digest=?", (g.fingerprint(g.s.encode((*B[:8], 2))),)
        )
    assert g.spend(p, B) == "unverified"


def test_terminal(tmp_path):
    p = tmp_path / "rx"
    setup_pair(p)
    assert g.s.dual.spend(p, B) == "accepted"
    assert g.restore(p, OP) == "terminal"


def test_missing_and_paused(tmp_path):
    p = tmp_path / "rx"
    setup_pair(p)
    assert g.s.dual.r.rx.disconnect(p) == "paused"
    assert g.restore(p, OP) == "missing"
    (p / "minimum.sqlite").rename(p / "offline")
    assert g.restore(p, OP) == "unavailable"


def test_original_quarantine(tmp_path):
    p = tmp_path / "rx"
    stage(p, "all_reset", [(A, B)])
    assert g.restore(p, OP, anchored=False) == "not_successor"
    assert (
        g.spend(
            p,
            A,
            anchored=False,
            issuer=p / "old/issuer.sqlite",
            evidence=p / "old/evidence.sqlite",
        )
        == "held"
    )
