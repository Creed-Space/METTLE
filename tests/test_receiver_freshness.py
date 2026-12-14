from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from threading import Event

import pytest
from evaluation import receiver_freshness as gate
from evaluation.delivery_receipt import readonly

A = ("case", "Y", "original", 3, "head", 0, "grant", "final", 0)
B = (*A[:7], "cancelled", 1)


@pytest.fixture
def p(tmp_path):
    folder = tmp_path / "trial"
    gate.provision(folder, [A])
    return folder


@pytest.mark.parametrize(
    "index,bad",
    [(2, "retired"), (4, "fork"), (5, 1), (6, "other"), (7, "cancelled"), (8, 1)],
)
def test_stale_does_not_spend(p, index, bad):
    request = list(A)
    request[index] = bad
    assert gate.receive(p, request) == "stale"
    with closing(readonly(p / "spent.sqlite")) as c:
        assert not c.execute("SELECT * FROM spent").fetchall()
    assert gate.receive(p, A) == "accepted"


@pytest.mark.parametrize("first", ["revoke", "spend"])
def test_force_both_lock_orders(p, first, monkeypatch):
    locked = Event()
    competing = Event()
    original = gate.transaction

    @contextmanager
    def pause(folder, *args):
        op = "spend" if args else "revoke"
        if op != first:
            assert locked.wait(10)
            competing.set()
        with original(folder, *args) as c:
            if op == first:
                locked.set()
                assert competing.wait(10)
            yield c

    monkeypatch.setattr(gate, "transaction", pause)
    with ThreadPoolExecutor(2) as pool:
        spend = pool.submit(gate.receive, p, A)
        revoke = pool.submit(gate.replace, p, A, B)
        assert (spend.result(), revoke.result()) == (
            ("stale", "replaced") if first == "revoke" else ("accepted", "terminal")
        )
    monkeypatch.setattr(gate, "transaction", original)
    assert gate.receive(p, B) == ("accepted" if first == "revoke" else "stale")
    with closing(readonly(p / "receiver.sqlite")) as c:
        assert c.execute("SELECT count(*) FROM effects").fetchone() == (
            int(first == "spend"),
        )


def test_cancellation_terminal(p):
    assert gate.replace(p, A, B) == "replaced"
    assert gate.replace(p, B, (*A[:8], 2)) == "invalid"
    assert gate.receive(p, B) == "accepted"
    assert gate.receive(p, B) == "retry"
    assert gate.receive(p, A) == "stale"


def test_rollback_and_lost_ack(p):
    assert gate.receive(p, A, cut="effect") == "interrupted"
    assert gate.replace(p, A, B) == "replaced"
    assert gate.receive(p, B, cut="ack") == "ack_lost"
    assert gate.receive(p, B) == "retry"
