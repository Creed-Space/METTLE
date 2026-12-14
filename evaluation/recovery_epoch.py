"""Fixed receiver experiment. Authorisation is a separate trusted operation."""

from contextlib import closing, contextmanager
from evaluation.archive_floor import connect, lookup
from evaluation.delivery_receipt import readonly, recover
from evaluation.freshness import mark
from evaluation.retained_finalisation import init as init_files, KEY


def init(p, identities):
    init_files(p)
    with closing(connect(p / "archive.sqlite")) as c, c:
        c.executescript("""
        CREATE TABLE epochs(k,slot,inc,epoch,phase,PRIMARY KEY(k,slot,inc));
        CREATE TABLE grants(k,slot,inc,n,head,epoch,ticket,state,
            PRIMARY KEY(k,slot,inc,n,epoch), UNIQUE(k,slot,inc,ticket));
        """)
        c.executemany("INSERT INTO epochs VALUES(?,?,?,0,'active')", identities)


@contextmanager
def transaction(p, receiver=False):
    with closing(connect(p / "archive.sqlite")) as c, c:
        if receiver:
            c.execute(
                "ATTACH DATABASE ? AS rx",
                ((p / "receiver.sqlite").resolve().as_uri() + "?mode=rw",),
            )
        for name in ("main", "rx") if receiver else ("main",):
            if (
                c.execute(f"PRAGMA {name}.journal_mode").fetchone()[0] != "delete"
                or c.execute(f"PRAGMA {name}.synchronous").fetchone()[0] < 2
            ):
                raise ValueError("requires rollback journals and full synchronisation")
        c.execute("BEGIN IMMEDIATE")
        yield c


SCOPE = "k=? AND slot=? AND inc=?"


def current(c, identity):
    return c.execute(
        "SELECT epoch,phase FROM epochs WHERE " + SCOPE, identity
    ).fetchone()


def advance(p, identity, expected, *, cut=False):
    with transaction(p) as c:
        if current(c, identity) != (expected, "active"):
            return "stale"
        c.execute(
            "UPDATE epochs SET epoch=epoch+1,phase='recovering' WHERE " + SCOPE,
            identity,
        )
        if cut:
            c.rollback()
            return "interrupted"
        c.execute(
            "UPDATE grants SET state='invalid' WHERE "
            + SCOPE
            + " AND state='prepared'",
            identity,
        )
    return "fenced"


def restore(p, folder, floor, case, slot, inc, entries, epoch, *, cut=False):
    identity = (case[0], slot, inc)
    # The fence was committed separately. An interrupted repair stays fenced.
    with transaction(p) as c:
        if current(c, identity) != (epoch, "recovering"):
            return "stale"
        status = recover(floor, p / "archive.sqlite", folder, case, slot, inc, entries)
        if status not in ("repaired", "retry"):
            return status
        if cut:
            return "interrupted"
        c.execute("UPDATE epochs SET phase='active' WHERE " + SCOPE, identity)
    return status


def authorise(p, floor, case, slot, inc, entries, epoch, ticket):
    identity = (case[0], slot, inc)
    _, n, head = mark(case, slot, inc, entries)
    key = (*identity, n)
    with transaction(p) as c, closing(readonly(floor)) as f:
        if current(c, identity) != (epoch, "active"):
            return "stale"
        if not n or lookup(f, case, slot, inc) != (n, head):
            return "fenced"
        delivered = c.execute(
            "SELECT n,head FROM deliveries WHERE " + SCOPE, identity
        ).fetchall()
        if any(
            i < 1 or i > n or mark(case, slot, inc, entries[:i])[2] != h
            for i, h in delivered
        ):
            return "fork"
        if any(i == n for i, _ in delivered):
            return "completed"
        if c.execute(
            "SELECT 1 FROM grants WHERE "
            + SCOPE
            + " AND (ticket=? OR (n=? AND (epoch=? OR state='cancelled')))",
            (*identity, ticket, n, epoch),
        ).fetchone():
            return "blocked"
        c.execute(
            "INSERT INTO grants VALUES(?,?,?,?,?,?,?,'prepared')",
            (*key, head, epoch, ticket),
        )
    return "prepared"


def finish(p, floor, case, slot, inc, entries, epoch, ticket, *, cancel=False):
    identity = (case[0], slot, inc)
    _, n, head = mark(case, slot, inc, entries)
    key = (*identity, n)
    with transaction(p, True) as c:
        grant = c.execute(
            "SELECT state FROM grants WHERE "
            + KEY
            + " AND head=? AND epoch=? AND ticket=?",
            (*key, head, epoch, ticket),
        ).fetchone()
        if not grant:
            return "unknown"
        proof = c.execute("SELECT head FROM deliveries WHERE " + KEY, key).fetchone()
        effect = c.execute("SELECT head FROM rx.effects WHERE " + KEY, key).fetchone()
        if grant == ("final",):
            return "retry" if proof == effect == (head,) else "inconsistent"
        if grant != ("prepared",) or current(c, identity) != (epoch, "active"):
            return "stale"
        if proof or effect:
            return "inconsistent"
        if cancel:
            c.execute(
                "UPDATE grants SET state='cancelled' WHERE " + KEY + " AND epoch=?",
                (*key, epoch),
            )
            return "cancelled"
        with closing(readonly(floor)) as f:
            if lookup(f, case, slot, inc) != (n, head):
                return "fenced"
            c.execute("INSERT INTO deliveries VALUES(?,?,?,?,?)", (*key, head))
            c.execute("INSERT INTO rx.effects VALUES(?,?,?,?,?)", (*key, head))
            c.execute(
                "UPDATE grants SET state='final' WHERE " + KEY + " AND epoch=?",
                (*key, epoch),
            )
            c.commit()
    return "finalised"
