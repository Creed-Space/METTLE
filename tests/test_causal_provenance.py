"""Control substitutions, physical custody, historical proof and concurrent commits."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import product
import sqlite3

import pytest

from evaluation import causal_provenance as gate
from evaluation import causal_provenance_study as study
from evaluation.archive_floor import connect
from evaluation.receiver_freshness import transaction
from evaluation.receiver_freshness_study import race

A = gate.Action("p", "notice", "blue", 1, 1)
B = gate.Action("q", "notice", "green", 1, 2)


@pytest.fixture
def p(tmp_path):
    root = tmp_path / "trial"
    gate.provision(root, [A, B], ["p", "q"])
    return root


def observed(p, attempt="one", action=A):
    gate.observe(p, attempt, action)
    return gate.Delivery(action, attempt, action.channel)


def counts(p):
    with transaction(p) as c:
        return [c.execute("SELECT sum(uses) FROM rx.effects").fetchone()[0]] + [
            c.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
            for t in ("rx.events", "receipts", "evidence.consumed", "closures")
        ]


@pytest.mark.parametrize("rx,tx", list(product(study.MAPS, repeat=2)))
@pytest.mark.parametrize("source", [1, 2])
def test_socket_observations_and_common_error(p, rx, tx, source):
    rows = list(study.deliver(p, {1: A, 2: B}, [(source, A)], rx, tx, "screened"))
    assert len(rows) == 1 and rows[0][5:7] == (source, source)
    # Truth comes from the selected sender, never from a returned label.
    accepted = rx == tx == ("exact" if source == 1 else "rotate")
    assert rows[0][-1] == ("applied" if accepted else "held")
    assert gate.settle(p, A) == ("fulfilled" if accepted else "held")
    assert counts(p) == [int(accepted)] * 5


def test_corrected_retry_cannot_rewrite_a_previous_event(p):
    actions = {1: A, 2: B}
    [first] = study.deliver(p, actions, [(2, A)], "rotate", "exact", "historical")
    [second] = study.deliver(p, actions, [(1, A)], "exact", "exact", "screened")
    assert first[-1] == "applied" and second[-1] == "conflict"
    assert first[3] != second[3]
    with transaction(p) as c:
        assert gate.inspect(c, A) == (True, True, False)
        assert c.execute("SELECT attempt FROM rx.effects WHERE uses=1").fetchone() == (
            first[3],
        )
    assert gate.settle(p, A) == "held"
    assert counts(p) == [1, 1, 1, 1, 0]


@pytest.mark.parametrize(
    "key,value",
    [
        ("parent", "q"),
        ("edge", "copy"),
        ("owner", "green"),
        ("generation", 2),
        ("channel", 2),
        ("channel", True),
        ("generation", 1.0),
    ],
)
def test_complete_binding_required(p, key, value):
    original = observed(p)
    changed = A._replace(**{key: value})
    assert gate.execute(p, original._replace(action=changed)) == "held"
    assert gate.execute(p, original) == "applied"
    assert gate.settle(p, changed) == "held"
    assert gate.settle(p, A) == "fulfilled"


def test_independent_edges_and_parent_receipt(tmp_path):
    p = tmp_path / "branches"
    second = A._replace(edge="second")
    gate.provision(p, [A, B, second], ["p"])
    first = observed(p)
    assert gate.execute(p, first._replace(action=second)) == "held"
    assert gate.execute(p, observed(p, "orphan", B)) == "held"
    assert gate.execute(p, first) == "applied"
    assert gate.settle(p, second) == "held"
    assert gate.execute(p, observed(p, "two", second)) == "applied"
    assert gate.settle(p, A) == gate.settle(p, second) == "fulfilled"
    assert counts(p) == [2] * 5


@pytest.mark.parametrize(
    "table",
    ["rx.events", "evidence.offers", "receipts", "rx.effects", "evidence.consumed"],
)
def test_partial_rollback_does_not_supply_positive_evidence(p, table):
    assert gate.execute(p, observed(p)) == "applied"
    with transaction(p) as c:
        c.execute(f"DELETE FROM {table} WHERE parent='p'")
    assert gate.settle(p, A) == "held"
    assert gate.execute(p, observed(p, "two")) in {"conflict", "held"}
    assert gate.settle(p, A) == "held"
    assert counts(p)[-1] == 0


def test_a_previous_offer_is_not_evidence_of_a_newer_commit(p):
    observed(p, "old")
    assert gate.settle(p, A) == "held"
    with pytest.raises(sqlite3.IntegrityError):
        gate.observe(p, "old", B)
    assert gate.execute(p, observed(p, "new")) == "applied"
    with transaction(p) as c:
        c.execute("DELETE FROM evidence.offers WHERE attempt='new'")
        assert gate.inspect(c, A) == (True, True, False)
    assert gate.settle(p, A) == "held"


@pytest.mark.parametrize("first", ["withdraw", "commit", "concurrent"])
def test_cancel_and_commit(p, first):
    job = observed(p)

    def spend():
        return gate.execute(p, job)

    def cancel():
        with transaction(p) as c:
            c.execute("UPDATE issuer.permits SET active=0 WHERE parent='p'")
            return c.execute("SELECT sum(uses) FROM rx.effects").fetchone()[0]

    if first == "concurrent":
        with ThreadPoolExecutor(2) as pool:
            result, already = race(pool, 0, spend, cancel)
    elif first == "commit":
        result, already = spend(), cancel()
    else:
        already, result = cancel(), spend()
    assert result == ("applied" if already else "held")
    assert gate.settle(p, A) == ("fulfilled" if already else "held")
    assert counts(p) == [already] * 5


def test_overlapping_attempts_and_closure(p):
    one, two = observed(p), observed(p, "two")
    with ThreadPoolExecutor(2) as pool:
        assert sorted(
            race(pool, 1, lambda: gate.execute(p, one), lambda: gate.execute(p, two))
        ) == ["applied", "recorded"]
        assert (
            race(pool, 0, lambda: gate.settle(p, A), lambda: gate.settle(p, A))
            == ["fulfilled"] * 2
        )
    assert counts(p) == [1] * 5


def test_rollback_on_interruption_before_receipt(p):
    job = observed(p)
    with closing(connect(p / "spent.sqlite")) as c:
        c.execute("""CREATE TRIGGER cut BEFORE INSERT ON receipts
                  BEGIN SELECT RAISE(ABORT,'interrupted'); END""")
    assert gate.execute(p, job) == "conflict" and counts(p) == [0] * 5
    with closing(connect(p / "spent.sqlite")) as c:
        c.execute("DROP TRIGGER cut")
    assert gate.execute(p, observed(p, "two")) == "applied"
    assert gate.settle(p, A) == "fulfilled"


def test_trigger_on_write_or_closure_cannot_fulfil_a_peer(p):
    job = observed(p)
    with closing(connect(p / "spent.sqlite")) as c:
        c.execute("""CREATE TRIGGER extra AFTER INSERT ON receipts
                     BEGIN INSERT INTO closures VALUES('q','notice','other'); END""")
    assert gate.execute(p, job) == "conflict" and counts(p) == [0] * 5
    with closing(connect(p / "spent.sqlite")) as c:
        c.execute("DROP TRIGGER extra")
        c.execute("""CREATE TRIGGER extra AFTER INSERT ON closures WHEN NEW.parent='p'
                     BEGIN INSERT INTO closures VALUES('q','notice','other'); END""")
    assert gate.execute(p, observed(p, "safe")) == "applied"
    assert gate.settle(p, A) == "conflict"
    assert counts(p) == [1, 1, 1, 1, 0]


def test_unavailable_recorder_does_not_get_recreated(p):
    job = observed(p)
    witness = p / "evidence.sqlite"
    backup = witness.rename(p / "offline")
    assert gate.execute(p, job) == gate.settle(p, A) == "unavailable"
    assert not witness.exists()
    backup.rename(witness)
    assert gate.execute(p, job) == "applied"
    assert gate.settle(p, A) == "fulfilled"


def test_bad_request_cannot_select_the_control(p):
    with pytest.raises(ValueError):
        list(study.deliver(p, {1: A}, [(1, A)], "exact", "exact", "typo"))
    assert gate.execute(p, None) == gate.settle(p, None) == "held"
    assert counts(p) == [0] * 5
