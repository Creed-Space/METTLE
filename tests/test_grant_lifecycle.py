"""Conformance checks for the offline, single-use delegation contract."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from evaluation import grant_lifecycle as ref
from evaluation.archive_floor import connect
from evaluation.receiver_freshness import transaction
from evaluation.receiver_freshness_study import race

A = ref.Action("batch", "outline", "amber", 1, 1)
B = ref.Action("batch", "fill", "jade", 1, 1)


@pytest.fixture
def p(tmp_path):
    folder = tmp_path / "ledger"
    ref.provision(folder, [A, B], ["batch"])
    return folder


def offer(p, a=A):
    d = ref.start(p, a, a, a.channel)
    assert isinstance(d, ref.Delivery)
    assert ref.release(p, d, d) == ref.release(p, d, d) == "released"
    return d


def counts(p):
    with transaction(p) as c:
        return [c.execute("SELECT sum(uses) FROM rx.effects").fetchone()[0]] + [
            c.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
            for t in ("rx.events", "receipts", "evidence.consumed", "closures")
        ]


@pytest.mark.parametrize("event", ("withdraw", "remove", "replace", "update"))
@pytest.mark.parametrize("released", (False, True))
def test_change_ends_pending_authority_even_if_fields_return(p, event, released):
    d = offer(p) if released else ref.start(p, A, A, 1)
    peer = offer(p, B)
    assert ref.change(p, A, event) == "changed"
    assert ref.change(p, A, event) == "held"
    a = A._replace(generation=2)
    if event in {"withdraw", "remove"}:
        assert ref.start(p, a, a, 1) == "held"
        assert ref.change(p, a, "reinstate") == "changed"
        a = a._replace(generation=3)
    assert ref.start(p, A, A, 1) == "held"
    assert ref.release(p, d, d) == ref.post(p, d) == "held"
    assert ref.settle(p, d) == "unknown"
    assert counts(p) == [0] * 5
    fresh = offer(p, a)
    for request in (peer, fresh):
        assert ref.post(p, request) == "applied"
        assert ref.settle(p, request) == ref.Receipt(request.action, request.attempt)
    assert counts(p) == [2] * 5


def test_original_receipt_survives_every_change(p):
    old, d = offer(p), offer(p)
    assert ref.post(p, old) == "held"
    assert ref.post(p, d) == "applied"
    expected = ref.Receipt(A, d.attempt)
    a = A
    for event in ("update", "replace", "remove", "reinstate", "withdraw", "reinstate"):
        assert ref.change(p, a, event) == "after_spend"
        a = a._replace(generation=a.generation + 1)
        assert ref.post(p, d) == "recorded"
        assert ref.start(p, a, a, 1) == "spent"
        assert ref.settle(p, d) == expected
        assert ref.settle(p, d._replace(action=a)) == ref.settle(p, old) == "unknown"
        assert ref.post(p, d._replace(action=a)) == ref.post(p, old) == "held"
    assert counts(p) == [1] * 5


def test_refusal_is_final_for_that_challenge(p):
    old = offer(p)
    d = ref.start(p, A, A, 1)
    assert ref.release(p, d, old) == ref.post(p, d) == "held"
    assert ref.release(p, d, None) == "declined"
    assert ref.release(p, d, d) == ref.post(p, d) == ref.post(p, old) == "held"
    assert ref.post(p, offer(p)) == "applied"


def test_separate_sources_and_binding(p):
    d = ref.start(p, A, A, 1)
    for other in (B, A._replace(owner="jade"), A._replace(generation=True)):
        assert ref.start(p, A, other, 1) == ref.start(p, other, A, 1) == "held"
        assert ref.release(p, d, d._replace(action=other)) == "held"
    for channel in (True, 1.0, None, 2):
        assert ref.start(p, A, A, channel) == "held"
        assert ref.post(p, d._replace(observed=channel)) == "held"
    assert ref.release(p, d, d) == "released"
    assert ref.post(p, d) == "applied"
    assert ref.settle(p, d._replace(action=B)) == "unknown"


@pytest.mark.parametrize(
    "table",
    (
        "rx.events",
        "evidence.starts",
        "evidence.offers",
        "receipts",
        "rx.effects",
        "issuer.heads",
        "evidence.heads",
        "evidence.consumed",
        "issuer.intents",
        "issuer.parents",
    ),
)
def test_missing_evidence_never_authorises_a_retry(p, table):
    d = offer(p)
    assert ref.post(p, d) == "applied"
    with transaction(p) as c:
        c.execute(f"DELETE FROM {table} WHERE parent='batch'")
    assert ref.settle(p, d) == "unknown"
    assert ref.post(p, d) == ref.start(p, A, A, 1) == "unknown"


def test_unavailable_file_and_inconsistent_generation(p):
    d = offer(p)
    path = p / "evidence.sqlite"
    archive = path.rename(p / "unavailable")
    assert ref.post(p, d) == ref.settle(p, d) == "unavailable"
    assert not path.exists()
    archive.rename(path)
    with transaction(p) as c:
        c.execute("UPDATE evidence.heads SET generation=2 WHERE edge='outline'")
    assert ref.post(p, d) == ref.change(p, A, "remove") == "unknown"
    assert counts(p) == [0] * 5


@pytest.mark.parametrize("current", [*ref.TABLES, None])
def test_one_surviving_current_head_and_common_rollback_limit(p, current):
    d = offer(p)
    with transaction(p) as c:
        old = c.execute("SELECT * FROM issuer.heads WHERE edge='outline'").fetchone()
    assert ref.change(p, A, "replace") == "changed"
    # Restore the complete pre-replacement state except for one head.
    # No effect or start was added between these two states.
    with transaction(p) as c:
        for table in ref.TABLES:
            if table != current:
                c.execute(
                    f"INSERT OR REPLACE INTO {table} VALUES(?,?,?,?,?,?,?,?)", old
                )
        if current != "issuer.heads":
            for table in ("issuer.intents", "issuer.permits"):
                c.execute(f"UPDATE {table} SET generation=1 WHERE edge='outline'")
    # Deliberate negative control: no local observation distinguishes total rollback.
    assert ref.post(p, d) == ("unknown" if current else "applied")


@pytest.mark.parametrize("cut", ("receipts", "closures"))
def test_interrupted_mutation_cannot_leak_a_peer_effect(p, cut):
    d = offer(p)
    with closing(connect(p / "spent.sqlite")) as c:
        c.execute(f"""CREATE TRIGGER cut AFTER INSERT ON {cut} WHEN NEW.edge='outline'
            BEGIN INSERT INTO closures VALUES('batch','fill','peer'); END""")
    written = int(cut == "closures")
    if written:
        assert ref.post(p, d) == "applied"
    assert (ref.settle if written else ref.post)(p, d) == "conflict"
    assert counts(p) == [written] * 4 + [0]
    with closing(connect(p / "spent.sqlite")) as c:
        c.execute("DROP TRIGGER cut")
    assert ref.post(p, d) == ("recorded" if written else "applied")
    assert ref.settle(p, d) == ref.Receipt(A, d.attempt)
    assert counts(p) == [1] * 5


def test_duplicate_and_concurrent_retries_share_one_receipt(p):
    d = offer(p)
    with ThreadPoolExecutor(2) as pool:

        def send():
            return ref.post(p, d)

        def read():
            return ref.settle(p, d)

        assert sorted(race(pool, 0, send, send)) == ["applied", "recorded"]
        assert race(pool, 1, read, read) == [ref.Receipt(A, d.attempt)] * 2
    assert counts(p) == [1] * 5
