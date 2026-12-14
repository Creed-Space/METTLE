"""Receiver experiment: precommit a reservation, then promote it with the effect."""

from contextlib import closing
import sqlite3

from evaluation.archive_floor import connect, lookup
from evaluation.delivery_receipt import create, readonly
from evaluation.freshness import mark

KEY = "k=? AND slot=? AND inc=? AND n=?"


def init(folder):
    folder.mkdir()
    archive = folder / "archive.sqlite"
    create(archive)
    with closing(connect(archive)) as c:
        c.execute(
            "CREATE TABLE reservations(k,slot,inc,n,head,state,PRIMARY KEY(k,slot,inc,n))"
        )
    with closing(sqlite3.connect(folder / "receiver.sqlite")) as c:
        c.execute("CREATE TABLE effects(k,slot,inc,n,head,PRIMARY KEY(k,slot,inc,n))")


def reserve(archive, floor, case, slot, inc, entries):
    _, n, head = mark(case, slot, inc, entries)
    key = (case[0], slot, inc, n)
    try:
        with closing(readonly(floor)) as f:
            if not n or lookup(f, case, slot, inc) != (n, head):
                return "fenced"
            with closing(connect(archive)) as c, c:
                c.execute("BEGIN IMMEDIATE")
                row = c.execute(
                    "SELECT head,state FROM reservations WHERE " + KEY, key
                ).fetchone()
                if row:
                    return row[1] if row[0] == head else "conflict"
                c.execute(
                    "INSERT INTO reservations VALUES(?,?,?,?,?,'prepared')",
                    (*key, head),
                )
    except sqlite3.OperationalError as exc:
        if exc.sqlite_errorcode == sqlite3.SQLITE_CANTOPEN:
            return "unavailable"
        raise
    return "prepared"


def finish(folder, floor, case, slot, inc, entries, *, cancel=False, cut=None):
    _, n, head = mark(case, slot, inc, entries)
    key = (case[0], slot, inc, n)
    try:
        with (
            closing(readonly(floor)) as f,
            closing(connect(folder / "receiver.sqlite")) as c,
            c,
        ):
            if not n or lookup(f, case, slot, inc) != (n, head):
                return "fenced"
            uri = (folder / "archive.sqlite").resolve().as_uri() + "?mode=rw"
            c.execute("ATTACH DATABASE ? AS retained", (uri,))
            for name in ("main", "retained"):
                if (
                    c.execute(f"PRAGMA {name}.journal_mode").fetchone()[0] != "delete"
                    or c.execute(f"PRAGMA {name}.synchronous").fetchone()[0] < 2
                ):
                    raise ValueError(
                        "requires rollback journals and full synchronisation"
                    )
            c.execute("BEGIN IMMEDIATE")
            reservation = c.execute(
                "SELECT head,state FROM retained.reservations WHERE " + KEY, key
            ).fetchone()
            effect = c.execute("SELECT head FROM effects WHERE " + KEY, key).fetchone()
            proof = c.execute(
                "SELECT head FROM retained.deliveries WHERE " + KEY, key
            ).fetchone()
            if effect or proof or reservation == (head, "final"):
                return (
                    "retry"
                    if effect == proof == (head,) and reservation == (head, "final")
                    else "inconsistent"
                )
            if not reservation:
                return "missing"
            if reservation[0] != head:
                return "conflict"
            if reservation[1] != "prepared":
                return "held"
            if cancel:
                c.execute(
                    "UPDATE retained.reservations SET state='cancelled' WHERE " + KEY,
                    key,
                )
                return "cancelled"
            c.execute("INSERT INTO retained.deliveries VALUES(?,?,?,?,?)", (*key, head))
            if cut == "proof":
                c.rollback()
                return "interrupted"
            c.execute("INSERT INTO effects VALUES(?,?,?,?,?)", (*key, head))
            c.execute(
                "UPDATE retained.reservations SET state='final' WHERE " + KEY, key
            )
            if cut == "effect":
                c.rollback()
                return "interrupted"
    except sqlite3.OperationalError as exc:
        if exc.sqlite_errorcode == sqlite3.SQLITE_CANTOPEN:
            return "unavailable"
        raise
    return "ack_lost" if cut == "ack" else "finalised"
