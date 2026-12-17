"""Offline reference: an initiating observation, release and durable single-use effect."""

from secrets import token_hex
import sqlite3
from typing import NamedTuple

from evaluation import causal_provenance as gate
from evaluation.causal_provenance import Action, Delivery, KEY
from evaluation.receiver_freshness import transaction

# Keep the receiver's receipt ledger current even before it spends a slot.
TABLES = ("main.heads", "issuer.heads", "evidence.heads")
TRANSITIONS = {
    ("active", "update"): "active",
    ("active", "replace"): "active",
    ("active", "withdraw"): "withdrawn",
    ("active", "remove"): "removed",
    ("withdrawn", "reinstate"): "active",
    ("removed", "reinstate"): "active",
}


class Head(NamedTuple):
    action: Action
    status: str
    phase: str
    attempt: str | None


class Receipt(NamedTuple):
    action: Action
    attempt: str


def provision(p, actions, committed_parents):
    """Trusted enrolment, once per ledger. Owner and channel are fixed per slot."""
    actions = list(actions)
    gate.provision(p, actions, committed_parents)
    with transaction(p) as c:
        for table in TABLES:
            c.execute(f"""CREATE TABLE {table}(
                parent,edge,owner,generation,channel,status,phase,attempt UNIQUE,
                PRIMARY KEY(parent,edge))""")
            c.execute(
                f"INSERT INTO {table} SELECT *,'active','idle',NULL FROM issuer.intents"
            )
        c.execute("""CREATE TABLE evidence.starts(
            attempt TEXT PRIMARY KEY,parent,edge,owner,generation,channel)""")


def _valid(d):
    return (
        type(d) is Delivery
        and gate._valid(d.action)
        and type(d.attempt) is str
        and bool(d.attempt)
        and type(d.observed) is int
        and d.observed == d.action.channel
    )


def _head(c, a):
    left, *others = (gate._one(c, t, a) for t in TABLES)
    if not left or any(other != left for other in others):
        return None
    h = Head(Action(*left[:5]), *left[5:])
    if not gate._valid(h.action) or h.status not in {"active", "withdrawn", "removed"}:
        return None
    expected = None if h.status == "removed" else (*h.action, int(h.status == "active"))
    if gate._one(c, "issuer.permits", a) != expected:
        return None
    intent = gate._one(c, "issuer.intents", a)
    if not intent or (*intent[:3], intent[4]) != (*h.action[:3], h.action.channel):
        return None
    original = Action(*intent)
    if h.phase == "spent":
        if (
            not gate.inspect(c, original).complete
            or original.generation > h.action.generation
        ):
            return None
        if gate._one(c, "receipts", a)[-1] != h.attempt:
            return None
    elif (
        original != h.action
        or gate._one(c, "rx.effects", a) != (*original[:3], 0, None)
        or any(
            gate._one(c, t, a)
            for t in ("receipts", "rx.events", "closures", "evidence.consumed")
        )
        or (h.status != "active" and h.phase != "idle")
    ):
        return None
    if h.phase == "idle":
        return h if h.attempt is None else None
    if h.phase not in {"started", "declined", "released", "spent"}:
        return None
    start = c.execute(
        "SELECT * FROM evidence.starts WHERE attempt=?", (h.attempt,)
    ).fetchone()
    if start != (h.attempt, *original):
        return None
    offer = c.execute(
        "SELECT * FROM evidence.offers WHERE attempt=?", (h.attempt,)
    ).fetchone()
    expected = start if h.phase in {"released", "spent"} else None
    return h if offer == expected else None


def _save(c, h, before, extra):
    """Check the actual write set, including any trigger effects, before commit."""
    for table in TABLES:
        c.execute(
            f"UPDATE {table} SET generation=?,status=?,phase=?,attempt=? WHERE {KEY}",
            (h.action.generation, *h[1:], *h.action[:2]),
        )
    if c.total_changes - before != len(TABLES) + extra or _head(c, h.action) != h:
        raise sqlite3.IntegrityError("incomplete transition")


@gate._fail_closed
def change(p, expected, event):
    """Trusted compare-and-advance. A removed row leaves a high-water mark."""
    if (
        not gate._valid(expected)
        or type(event) is not str
        or expected.generation == 2**63 - 1
    ):
        return "held"
    with transaction(p) as c:
        h = _head(c, expected)
        if not h:
            return "unknown"
        status = TRANSITIONS.get((h.status, event))
        if h.action != expected or status is None:
            return "held"
        a = expected._replace(generation=expected.generation + 1)
        before = c.total_changes
        if event == "remove":
            c.execute(f"DELETE FROM issuer.permits WHERE {KEY}", a[:2])
        elif event == "replace" or h.status == "removed":
            c.execute("INSERT OR REPLACE INTO issuer.permits VALUES(?,?,?,?,?,1)", a)
        else:
            c.execute(
                f"UPDATE issuer.permits SET generation=?,active=? WHERE {KEY}",
                (a.generation, int(status == "active"), *a[:2]),
            )
        if h.phase == "spent":
            _save(c, h._replace(action=a, status=status), before, 1)
            return "after_spend"
        c.execute(
            f"UPDATE issuer.intents SET generation=? WHERE {KEY}",
            (a.generation, *a[:2]),
        )
        _save(c, Head(a, status, "idle", None), before, 2)
        return "changed"


@gate._fail_closed
def start(p, proposal, origin, observed):
    """Called by the trusted ingress adapter on a new GO, before queuing.

    origin is the independent sender observation for this frame. A network
    retry reuses the resulting Delivery; it must never call start again.
    """
    if (
        not gate._valid(proposal)
        or not gate._valid(origin)
        or origin != proposal
        or type(observed) is not int
        or observed != proposal.channel
    ):
        return "held"
    with transaction(p) as c:
        h = _head(c, proposal)
        if not h:
            return "unknown"
        if h.phase == "spent":
            return "spent"
        if h.action != proposal or h.status != "active" or not gate._ready(c, proposal):
            return "held"
        attempt = token_hex(24)
        before = c.total_changes
        c.execute("INSERT INTO evidence.starts VALUES(?,?,?,?,?,?)", (attempt, *origin))
        _save(c, h._replace(phase="started", attempt=attempt), before, 1)
        return Delivery(proposal, attempt, observed)


@gate._fail_closed
def release(p, d, response):
    """Require the sender's separate confirmation of this exact attempt. None declines."""
    if not _valid(d) or (
        response is not None and (not _valid(response) or response != d)
    ):
        return "held"
    with transaction(p) as c:
        h = _head(c, d.action)
        if not h:
            return "unknown"
        if (
            h.action != d.action
            or h.attempt != d.attempt
            or h.status != "active"
            or not gate._ready(c, d.action)
        ):
            return "held"
        phase = "declined" if response is None else "released"
        if h.phase == phase:
            return phase
        if h.phase != "started":
            return "held"
        before = c.total_changes
        if response is not None:
            c.execute(
                "INSERT INTO evidence.offers VALUES(?,?,?,?,?,?)",
                (d.attempt, *d.action),
            )
        _save(c, h._replace(phase=phase), before, int(response is not None))
        return phase


def _winner(c, h, d):
    return bool(
        h
        and h.phase == "spent"
        and h.attempt == d.attempt
        and gate.inspect(c, d.action).complete
    )


@gate._fail_closed
def post(p, d):
    """Assemble both witnesses and spend the stable parent/edge in one transaction."""
    if not _valid(d):
        return "held"
    with transaction(p) as c:
        h = _head(c, d.action)
        if not h:
            return "unknown"
        if _winner(c, h, d):
            return "recorded"
        if h != Head(d.action, "active", "released", d.attempt) or not gate._ready(
            c, d.action
        ):
            return "held"
        before = c.total_changes
        if gate._record(c, d) != 4:
            raise sqlite3.IntegrityError("unexpected effect")
        _save(c, h._replace(phase="spent"), before, 4)
        return "applied"


@gate._fail_closed
def settle(p, d):
    """Only the original attempt can close. Every non-Receipt leaves attribution open."""
    if not _valid(d):
        return "unknown"
    with transaction(p) as c:
        if not _winner(c, _head(c, d.action), d):
            return "unknown"
        if not gate._one(c, "closures", d.action):
            before = c.total_changes
            c.execute("INSERT INTO closures VALUES(?,?,?)", (*d.action[:2], d.attempt))
            if c.total_changes != before + 1 or not _winner(c, _head(c, d.action), d):
                raise sqlite3.IntegrityError("incomplete closure")
        return Receipt(d.action, d.attempt)
