"""Offline Suite 13. A downstream write and its acknowledgement are separate decisions."""

from contextlib import closing
from functools import wraps
import sqlite3
from typing import NamedTuple

from evaluation.archive_floor import connect
from evaluation.receiver_freshness import transaction


class Action(NamedTuple):
    parent: str
    edge: str
    owner: str
    generation: int
    channel: int


class Delivery(NamedTuple):
    action: Action
    attempt: str
    observed: int | None


class Proof(NamedTuple):
    committed: bool
    receiver: bool
    sender: bool

    @property
    def complete(self):
        return all(self)


KEY = "parent=? AND edge=?"
SCHEMAS = {
    "spent": """
        CREATE TABLE receipts(parent,edge,owner,generation,attempt UNIQUE NOT NULL,
                              PRIMARY KEY(parent,edge));
        CREATE TABLE closures(parent,edge,attempt UNIQUE NOT NULL,PRIMARY KEY(parent,edge));
    """,
    "receiver": """
        CREATE TABLE effects(parent,edge,owner,uses,attempt UNIQUE,PRIMARY KEY(parent,edge));
        CREATE TABLE events(parent,edge,owner,generation,channel,attempt UNIQUE,active,
                            PRIMARY KEY(parent,edge));
    """,
    "issuer": """
        CREATE TABLE parents(parent PRIMARY KEY);
        CREATE TABLE intents(parent,edge,owner,generation,channel,PRIMARY KEY(parent,edge));
        CREATE TABLE permits(parent,edge,owner,generation,channel,active,PRIMARY KEY(parent,edge));
    """,
    "evidence": """
        CREATE TABLE offers(attempt TEXT PRIMARY KEY,parent,edge,owner,generation,channel);
        CREATE TABLE consumed(parent,edge,attempt UNIQUE NOT NULL,PRIMARY KEY(parent,edge));
    """,
}
TRACE = """
CREATE TEMP TRIGGER capture AFTER UPDATE OF uses ON rx.effects BEGIN
   INSERT INTO events
   SELECT NEW.parent,NEW.edge,NEW.owner,generation,ingress(),NEW.attempt,active
   FROM permits WHERE parent=NEW.parent AND edge=NEW.edge;
END
"""


def _valid(a):
    return (
        type(a) is Action
        and all(type(x) is str and x for x in a[:3])
        and all(type(x) is int and 0 < x < 2**63 for x in a[3:])
    )


def provision(p, actions, committed_parents):
    """Trusted enrolment. A parent does not imply permission for any child."""
    actions = list(actions)
    if not all(map(_valid, actions)):
        raise ValueError("invalid downstream action")
    p.mkdir()
    for name, schema in SCHEMAS.items():
        with closing(sqlite3.connect(p / (name + ".sqlite"))) as c:
            c.executescript(schema)
    with transaction(p) as c:
        c.executemany(
            "INSERT INTO issuer.parents VALUES(?)", [(x,) for x in committed_parents]
        )
        c.executemany("INSERT INTO issuer.intents VALUES(?,?,?,?,?)", actions)
        c.execute("INSERT INTO issuer.permits SELECT *,1 FROM issuer.intents")
        c.execute(
            "INSERT INTO rx.effects SELECT parent,edge,owner,0,NULL FROM issuer.intents"
        )


def observe(p, attempt, action):
    """Sender endpoint records what it intended on this channel. Never infer it from a reply."""
    if not _valid(action) or type(attempt) is not str or not attempt:
        raise ValueError("invalid observation")
    with closing(connect(p / "evidence.sqlite")) as c, c:
        c.execute("INSERT INTO offers VALUES(?,?,?,?,?,?)", (attempt, *action))


def _one(c, table, action):
    return c.execute(f"SELECT * FROM {table} WHERE {KEY}", action[:2]).fetchone()


def _offered(c, attempt, a):
    return c.execute(
        "SELECT * FROM evidence.offers WHERE attempt=?", (attempt,)
    ).fetchone() == (attempt, *a)


def _enrolled(c, a):
    return (
        _one(c, "issuer.intents", a) == a
        and c.execute(
            "SELECT 1 FROM issuer.parents WHERE parent=?", (a.parent,)
        ).fetchone()
        is not None
    )


def inspect(c, a):
    """Both observations must concern the attempt stamped on the actual effect."""
    if not _valid(a):
        return Proof(False, False, False)
    effect = _one(c, "rx.effects", a)
    receipt = _one(c, "receipts", a)
    if not receipt or not _enrolled(c, a):
        return Proof(False, False, False)
    attempt = receipt[-1]
    if (
        type(attempt) is not str
        or not attempt
        or receipt != (*a[:4], attempt)
        or effect != (*a[:3], 1, attempt)
        or _one(c, "evidence.consumed", a) != (*a[:2], attempt)
        or _one(c, "closures", a) not in (None, (*a[:2], attempt))
    ):
        return Proof(False, False, False)
    return Proof(
        True,
        _one(c, "rx.events", a) == (*a, attempt, 1),
        _offered(c, attempt, a),
    )


def _ready(c, a):
    return (
        _enrolled(c, a)
        and _one(c, "issuer.permits", a) == (*a, 1)
        and _one(c, "rx.effects", a) == (*a[:3], 0, None)
        and not any(
            _one(c, t, a)
            for t in ("receipts", "rx.events", "closures", "evidence.consumed")
        )
    )


def _record(c, delivery):
    """The study also uses this primitive to reproduce an unguarded historical write."""
    a, attempt, observed = delivery
    c.create_function("ingress", 0, lambda: observed)
    c.execute(TRACE)
    before = c.total_changes
    c.execute(
        f"UPDATE rx.effects SET uses=uses+1,attempt=? WHERE {KEY}", (attempt, *a[:2])
    )
    c.execute("INSERT INTO receipts VALUES(?,?,?,?,?)", (*a[:4], attempt))
    c.execute("INSERT INTO evidence.consumed VALUES(?,?,?)", (*a[:2], attempt))
    return c.total_changes - before


def _fail_closed(operation):
    @wraps(operation)
    def run(*args, **kwargs):
        try:
            return operation(*args, **kwargs)
        except sqlite3.IntegrityError:
            return "conflict"
        except sqlite3.OperationalError as exc:
            if getattr(exc, "sqlite_errorname", "") in (
                "SQLITE_CANTOPEN",
                "SQLITE_BUSY",
                "SQLITE_LOCKED",
            ):
                return "unavailable"
            raise

    return run


@_fail_closed
def execute(p, delivery):
    """Require both endpoint observations under the same lock as the effect."""
    if type(delivery) is not Delivery:
        return "held"
    a, attempt, observed = delivery
    if (
        not _valid(a)
        or type(attempt) is not str
        or not attempt
        or type(observed) is not int
        or observed != a.channel
    ):
        return "held"
    with transaction(p) as c:
        if not _offered(c, attempt, a):
            return "held"
        if _one(c, "receipts", a):
            return "recorded" if inspect(c, a).complete else "conflict"
        if not _ready(c, a):
            return "held"
        if _record(c, delivery) != 4 or not inspect(c, a).complete:
            c.rollback()
            return "conflict"
    return "applied"


@_fail_closed
def settle(p, expected):
    """Called with the sender's original obligation, never with a retry's payload."""
    if not _valid(expected):
        return "held"
    with transaction(p) as c:
        if not inspect(c, expected).complete:
            return "held"
        if not _one(c, "closures", expected):
            before = c.total_changes
            c.execute(
                f"INSERT INTO closures SELECT parent,edge,attempt FROM receipts WHERE {KEY}",
                expected[:2],
            )
            if c.total_changes - before != 1 or not inspect(c, expected).complete:
                c.rollback()
                return "conflict"
    return "fulfilled"
