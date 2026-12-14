"""Terminal grant decisions in the local SQLite witness experiment."""

from contextlib import closing
import sqlite3

from evaluation import epoch_witness as epoch
from evaluation import recovery_epoch as local
from evaluation.archive_floor import connect, lookup
from evaluation.delivery_receipt import readonly
from evaluation.freshness import mark
from evaluation.retained_finalisation import KEY


def init(path, identities):
    epoch.init(path, identities)
    with closing(connect(path)) as c:
        c.executescript("""
        CREATE TABLE issued(k,slot,inc,n,head,epoch,ticket,
            PRIMARY KEY(k,slot,inc,n,epoch), UNIQUE(k,slot,inc,ticket));
        CREATE TABLE decisions(k,slot,inc,n,head,epoch,ticket,
            result TEXT NOT NULL CHECK(result IN ('cancelled','final')),
            PRIMARY KEY(k,slot,inc,n));
        """)


def issue(path, p, floor, case, slot, inc, entries, generation, ticket):
    """Trusted issuer only. Reconcile lost issue acknowledgements without a new grant."""
    identity = (case[0], slot, inc)
    _, n, head = mark(case, slot, inc, entries)
    key = (*identity, n)
    with epoch.locked(path) as c:
        if c is None:
            return "unavailable"
        if epoch.tip(c, identity) != generation or epoch.state(p, identity) != (
            generation,
            "active",
        ):
            return "stale"
        if c.execute("SELECT 1 FROM decisions WHERE " + KEY, key).fetchone():
            return "terminal"
        known = c.execute(
            "SELECT head,ticket FROM issued WHERE " + KEY + " AND epoch=?",
            (*key, generation),
        ).fetchone()
        if known:
            return "retry" if known == (head, ticket) else "conflict"
        if c.execute(
            "SELECT 1 FROM issued WHERE " + local.SCOPE + " AND ticket=?",
            (*identity, ticket),
        ).fetchone():
            return "conflict"
        result = local.authorise(p, floor, case, slot, inc, entries, generation, ticket)
        if result != "prepared":
            with closing(readonly(p / "archive.sqlite")) as a:
                row = a.execute(
                    "SELECT head,ticket,state FROM grants WHERE "
                    + KEY
                    + " AND epoch=?",
                    (*key, generation),
                ).fetchone()
            if result != "blocked" or row != (head, ticket, "prepared"):
                return result
        c.execute(
            "INSERT INTO issued VALUES(?,?,?,?,?,?,?)", (*key, head, generation, ticket)
        )
    return "prepared"


def decide(
    path,
    p,
    floor,
    case,
    slot,
    inc,
    entries,
    generation,
    ticket,
    *,
    cancel=False,
    cut=None,
):
    identity = (case[0], slot, inc)
    _, n, head = mark(case, slot, inc, entries)
    key = (*identity, n)
    binding = (head, generation, ticket)
    result = "cancelled" if cancel else "final"
    try:
        c = connect(path)
    except sqlite3.OperationalError as exc:
        if exc.sqlite_errorcode == sqlite3.SQLITE_CANTOPEN:
            return "unavailable"
        raise
    with closing(c), c:
        for alias, name in (("authority", "archive"), ("rx", "receiver")):
            uri = (p / (name + ".sqlite")).resolve().as_uri() + "?mode=rw"
            c.execute(f"ATTACH DATABASE ? AS {alias}", (uri,))
        for schema in ("main", "authority", "rx"):
            if (
                c.execute(f"PRAGMA {schema}.journal_mode").fetchone()[0] != "delete"
                or c.execute(f"PRAGMA {schema}.synchronous").fetchone()[0] < 2
            ):
                raise ValueError("requires full synchronous rollback journals")
        c.execute("BEGIN IMMEDIATE")
        known = c.execute(
            "SELECT head,epoch,ticket FROM issued WHERE " + KEY + " AND epoch=?",
            (*key, generation),
        ).fetchone()
        if known != binding:
            return "unwitnessed"
        decision = c.execute(
            "SELECT head,epoch,ticket,result FROM decisions WHERE " + KEY, key
        ).fetchone()
        grant = c.execute(
            "SELECT head,epoch,ticket,state FROM authority.grants WHERE "
            + KEY
            + " AND epoch=?",
            (*key, generation),
        ).fetchone()
        effect = c.execute("SELECT head FROM rx.effects WHERE " + KEY, key).fetchone()
        proof = c.execute(
            "SELECT head FROM authority.deliveries WHERE " + KEY, key
        ).fetchone()
        if decision:
            if decision != (*binding, result):
                return "conflict"
            expected = None if cancel else (head,)
            return (
                "retry"
                if grant == decision and effect == proof == expected
                else "diverged"
            )
        if epoch.tip(c, identity) != generation or local.current(c, identity) != (
            generation,
            "active",
        ):
            return "stale"
        if grant != (*binding, "prepared") or proof or effect:
            return "diverged"
        # Cancellation is allowed even when the publisher is offline.
        c.execute(
            "INSERT INTO decisions VALUES(?,?,?,?,?,?,?,?)", (*key, *binding, result)
        )
        if cut == "decision":
            c.rollback()
            return "interrupted"
        c.execute(
            "UPDATE authority.grants SET state=? WHERE " + KEY + " AND epoch=?",
            (result, *key, generation),
        )
        if not cancel:
            with closing(readonly(floor)) as f:
                if lookup(f, case, slot, inc) != (n, head):
                    c.rollback()
                    return "fenced"
                c.execute(
                    "INSERT INTO authority.deliveries VALUES(?,?,?,?,?)", (*key, head)
                )
                c.execute("INSERT INTO rx.effects VALUES(?,?,?,?,?)", (*key, head))
                if cut == "effect":
                    c.rollback()
                    return "interrupted"
                c.commit()
    return "ack_lost" if cut == "ack" else result
