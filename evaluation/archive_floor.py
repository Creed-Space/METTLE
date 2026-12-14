"""External minimum for the local corroborated-repair experiment."""

from contextlib import closing
import sqlite3

from evaluation.corroborated import repair
from evaluation.freshness import mark


def create(path):
    with closing(sqlite3.connect(path)) as c:
        c.execute(
            "CREATE TABLE floors(k TEXT,slot TEXT,inc TEXT,n INTEGER,head TEXT,PRIMARY KEY(k,slot,inc))"
        )


def connect(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True, timeout=10)


def lookup(c, case, slot, inc):
    return c.execute(
        "SELECT n,head FROM floors WHERE k=? AND slot=? AND inc=?", (case[0], slot, inc)
    ).fetchone()


def publish(path, case, slot, inc, entries):
    """Only the trusted publisher calls this, never recovery."""
    if not entries:
        return "empty"
    target = mark(case, slot, inc, entries)
    with closing(connect(path)) as c, c:
        c.execute("BEGIN IMMEDIATE")
        old = lookup(c, case, slot, inc)
        if old:
            n, head = old
            if (
                n > len(entries)
                or n < 1
                or mark(case, slot, inc, entries[:n])[2] != head
            ):
                return "rejected"
            if n == len(entries):
                return "retry"
        c.execute(
            "INSERT OR REPLACE INTO floors VALUES (?,?,?,?,?)", (case[0], slot, *target)
        )
    return "published"


def recover(path, folder, case, slot, inc, entries):
    # Serialise against publication; no changes to the independently retained file.
    try:
        conn = connect(path)
    except sqlite3.OperationalError:
        return "unavailable"
    with closing(conn) as c, c:
        c.execute("BEGIN IMMEDIATE")
        floor = lookup(c, case, slot, inc)
        if floor is None:
            return "missing"
        n, head = floor
        if type(n) is not int or n < 1 or n > len(entries):
            return "below_floor"
        if mark(case, slot, inc, entries[:n])[2] != head:
            return "fork"
        return repair(folder, case, slot, inc, entries)
