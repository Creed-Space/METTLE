"""Local monotonic witness experiment. One lock order: witness, grants, receiver."""

from contextlib import closing, contextmanager
import sqlite3

from evaluation import recovery_epoch as local
from evaluation.archive_floor import connect
from evaluation.delivery_receipt import readonly


def init(path, identities):
    with closing(sqlite3.connect(path)) as c, c:
        c.execute(
            "CREATE TABLE history(k,slot,inc,epoch INTEGER NOT NULL,PRIMARY KEY(k,slot,inc,epoch))"
        )
        c.executemany("INSERT INTO history VALUES(?,?,?,0)", identities)


@contextmanager
def locked(path):
    try:
        c = connect(path)
    except sqlite3.OperationalError as exc:
        if exc.sqlite_errorcode != sqlite3.SQLITE_CANTOPEN:
            raise
        yield None
        return
    with closing(c), c:
        if (
            c.execute("PRAGMA journal_mode").fetchone()[0] != "delete"
            or c.execute("PRAGMA synchronous").fetchone()[0] < 2
        ):
            raise ValueError("requires full synchronous rollback journal")
        c.execute("BEGIN IMMEDIATE")
        yield c


def tip(c, identity):
    n, low, high = c.execute(
        "SELECT count(*),min(epoch),max(epoch) FROM history WHERE " + local.SCOPE,
        identity,
    ).fetchone()
    return high if n and low == 0 and n == high + 1 else None


def state(folder, identity):
    with closing(readonly(folder / "archive.sqlite")) as c:
        return local.current(c, identity)


def advance(path, folder, identity, expected, *, cut=None):
    # No local recovery is acknowledged until the witness has committed.
    with locked(path) as c:
        if c is None:
            return "unavailable"
        old = tip(c, identity)
        if old is None:
            return "missing"
        if state(folder, identity) != (expected, "active"):
            return "stale"
        if old == expected:
            c.execute("INSERT INTO history VALUES(?,?,?,?)", (*identity, expected + 1))
            if cut == "uncommitted":
                c.rollback()
                return "aborted"
        elif old != expected + 1:
            return "mismatch"
    if cut == "published":
        return "ack_lost"
    with locked(path) as c:
        if c is None:
            return "unavailable"
        if tip(c, identity) != expected + 1:
            return "mismatch"
        return local.advance(folder, identity, expected)


def guarded(path, folder, identity, operation):
    # Keep the witness stable until the local operation has committed.
    with locked(path) as c:
        if c is None:
            return "unavailable"
        witnessed = tip(c, identity)
        if witnessed is None:
            return "missing"
        row = state(folder, identity)
        if not row or row[0] != witnessed:
            return "mismatch"
        return operation()


def restore(path, folder, checkpoints, floor, case, slot, inc, entries, epoch):
    return guarded(
        path,
        folder,
        (case[0], slot, inc),
        lambda: local.restore(
            folder, checkpoints, floor, case, slot, inc, entries, epoch
        ),
    )


def authorise(path, folder, floor, case, slot, inc, entries, epoch, ticket):
    return guarded(
        path,
        folder,
        (case[0], slot, inc),
        lambda: local.authorise(folder, floor, case, slot, inc, entries, epoch, ticket),
    )


def finish(
    path, folder, floor, case, slot, inc, entries, epoch, ticket, *, cancel=False
):
    return guarded(
        path,
        folder,
        (case[0], slot, inc),
        lambda: local.finish(
            folder, floor, case, slot, inc, entries, epoch, ticket, cancel=cancel
        ),
    )
