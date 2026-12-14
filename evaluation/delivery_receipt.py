"""Local receipt archive. A delivery is evidence for its full history prefix."""

from contextlib import closing, ExitStack
import sqlite3

from evaluation.archive_floor import connect, lookup
from evaluation.corroborated import repair
from evaluation.freshness import mark


def create(path):
    with closing(sqlite3.connect(path)) as c:
        c.execute(
            "CREATE TABLE deliveries(k TEXT,slot TEXT,inc TEXT,n INTEGER,head TEXT,PRIMARY KEY(k,slot,inc,n))"
        )


def readonly(path):
    c = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        if c.execute("PRAGMA journal_mode").fetchone()[0] != "delete":
            raise ValueError("requires rollback journal")
        c.execute("BEGIN")
        return c
    except Exception:
        c.close()
        raise


def retain(path, receiver, case, slot, inc):
    """Export committed effects from a trusted receiver, never sender intent."""
    identity = (case[0], slot, inc)
    with closing(readonly(receiver)) as source:
        rows = source.execute(
            "SELECT n,head FROM effects WHERE k=? AND slot=? AND inc=? AND attempts>0 ORDER BY n",
            identity,
        ).fetchall()
    if not rows:
        return "empty"
    with closing(connect(path)) as c, c:
        c.execute("BEGIN IMMEDIATE")
        known = dict(
            c.execute(
                "SELECT n,head FROM deliveries WHERE k=? AND slot=? AND inc=?", identity
            )
        )
        if any(n in known and known[n] != head for n, head in rows):
            return "conflict"
        new = [(*identity, n, head) for n, head in rows if n not in known]
        c.executemany("INSERT INTO deliveries VALUES(?,?,?,?,?)", new)
    return "retained" if new else "retry"


def recover(floor_path, receipts, folder, case, slot, inc, entries):
    # Read transactions keep shared locks through repair, including its commit.
    with ExitStack() as stack:
        try:
            floor = stack.enter_context(closing(readonly(floor_path)))
            minimum = lookup(floor, case, slot, inc)
            if not minimum:
                return "missing_floor"
            archive = stack.enter_context(closing(readonly(receipts)))
            rows = archive.execute(
                "SELECT n,head FROM deliveries WHERE k=? AND slot=? AND inc=? ORDER BY n",
                (case[0], slot, inc),
            ).fetchall()
        except sqlite3.OperationalError:
            return "unavailable"
        if not rows:
            return "unknown"
        for source, records in (("publisher", [minimum]), ("receiver", rows)):
            for n, head in records:
                if type(n) is not int or n < 1 or n > len(entries):
                    return source + "_position"
                if mark(case, slot, inc, entries[:n])[2] != head:
                    return source + "_fork"
        return repair(folder, case, slot, inc, entries)
