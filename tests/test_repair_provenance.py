from evaluation import repair_provenance as g
from evaluation.epoch_witness import locked
from evaluation.single_survivor_study import setup

A = ("case", "slot", "original", 1, "head", 0, "ticket", "final", 0)
B = (*A[:7], "cancelled", 1)
OP = g.r.operation_id(A)


def pair(p):
    setup(p, "sender_online", "paired", [(A, B)])
    g.trace(p)
    g.enrol(p / "fresh.sqlite", [B])


def test_atomic_trace(tmp_path):
    p = tmp_path / "rx"
    pair(p)
    assert g.r.repair(p, OP, cut=True) == "interrupted"
    with locked(p / "online.sqlite") as c:
        assert c.execute("SELECT * FROM repairs").fetchall() == []
    assert g.r.repair(p, OP) == "repaired"
    assert g.release(p, B) == "untraced"
    assert g.r.gate.restore(p, OP) == "restored"
    assert g.release(p, B) == "accepted"
    assert g.release(p, B) == "retry"


def test_same_generation_fork(tmp_path):
    p = tmp_path / "rx"
    pair(p)
    assert g.r.repair(p, OP) == "repaired"
    assert g.r.gate.restore(p, OP) == "restored"
    with locked(p / "fresh.sqlite") as c:
        c.execute(
            "UPDATE current SET binding=?", (g.r.encode((*B[:6], "fork", *B[7:])),)
        )
    assert g.release(p, B) == "superseded"


def test_ambiguous_proof(tmp_path):
    p = tmp_path / "rx"
    pair(p)
    assert g.r.repair(p, OP) == "repaired"
    assert g.r.gate.restore(p, OP) == "restored"
    with locked(p / "minimum.sqlite") as c:
        c.execute(
            "INSERT INTO repairs VALUES(?,?,?,?,?,?)",
            (OP, "online", "minimum", g.r.encode(A), g.r.encode(B), "duplicate"),
        )
    assert g.release(p, B) == "untraced"


def test_no_trace_schema(tmp_path):
    p = tmp_path / "rx"
    setup(p, "sender_receiver", "paired", [(A, B)])
    g.enrol(p / "fresh.sqlite", [B])
    assert g.r.repair(p, OP) == "repaired"
    assert g.r.gate.restore(p, OP) == "restored"
    assert g.release(p, B) == "untraced"
