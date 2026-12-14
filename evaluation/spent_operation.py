"""Local receiver for prevalidated decisions. IDs remain stable across attempts."""

from contextlib import closing
import sqlite3

from evaluation.archive_floor import connect
from evaluation.decoder_study import digest


def operation_id(row, *, per_attempt=False):
    key, slot, _, position, _, _, _, _, attempt = row
    scope = ["mettle.receiver.v1", key, slot, position]
    return digest(scope + ["attempt", attempt] if per_attempt else scope)


def init(p):
    p.mkdir()
    with closing(sqlite3.connect(p / "spent.sqlite")) as c:
        c.execute(
            "CREATE TABLE spent(op TEXT PRIMARY KEY,head TEXT,action TEXT,receipt TEXT)"
        )
    with closing(sqlite3.connect(p / "receiver.sqlite")) as c:
        # Deliberately no operation uniqueness constraint on the effect sink.
        c.executescript("""
        CREATE TABLE journal(op TEXT,head TEXT,action TEXT,receipt TEXT);
        CREATE TABLE effects(op TEXT,head TEXT);
        """)


def receive(p, row, *, per_attempt=False, cut=None, register=None):
    """Return the first receipt on identical retries; fail closed on missing evidence."""
    op = operation_id(row, per_attempt=per_attempt)
    head, action = row[4], row[7]
    if action not in ("final", "cancelled") or not head:
        raise ValueError("invalid decision")
    receipt = digest(["terminal", op, head, action])
    record = (op, head, action, receipt)
    try:
        with closing(connect(register or p / "spent.sqlite")) as c, c:
            uri = (p / "receiver.sqlite").resolve().as_uri() + "?mode=rw"
            c.execute("ATTACH DATABASE ? AS rx", (uri,))
            for db in ("main", "rx"):
                if (
                    c.execute(f"PRAGMA {db}.journal_mode").fetchone()[0] != "delete"
                    or c.execute(f"PRAGMA {db}.synchronous").fetchone()[0] < 2
                ):
                    raise ValueError("requires full synchronous rollback journals")
            c.execute("BEGIN IMMEDIATE")
            saved = c.execute("SELECT * FROM spent WHERE op=?", (op,)).fetchone()
            journal = c.execute("SELECT * FROM rx.journal WHERE op=?", (op,)).fetchall()
            effects = c.execute(
                "SELECT head FROM rx.effects WHERE op=?", (op,)
            ).fetchall()
            if journal != ([saved] if saved else []) or effects != (
                [(saved[1],)] if saved and saved[2] == "final" else []
            ):
                return "diverged", None
            if saved:
                if saved != record:
                    return "conflict", None
                return "retry", saved[3]
            c.execute("INSERT INTO spent VALUES(?,?,?,?)", record)
            if cut == "register":
                c.rollback()
                return "interrupted", None
            if action == "final":
                c.execute("INSERT INTO rx.effects VALUES(?,?)", (op, head))
            c.execute("INSERT INTO rx.journal VALUES(?,?,?,?)", record)
            if cut == "effect":
                c.rollback()
                return "interrupted", None
    except sqlite3.OperationalError as exc:
        if exc.sqlite_errorcode == sqlite3.SQLITE_CANTOPEN:
            return "unavailable", None
        raise
    return ("ack_lost", None) if cut == "ack" else ("accepted", receipt)
