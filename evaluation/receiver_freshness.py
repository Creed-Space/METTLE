"""Receiver freshness gate. Authority changes and spending share a lock order."""

from contextlib import closing, contextmanager
import json
import sqlite3

from evaluation.archive_floor import connect
from evaluation.decoder_study import digest
from evaluation.spent_operation import operation_id, init


def encode(row):
    return json.dumps(row, separators=(",", ":"))


def provision(p, rows):
    init(p)
    for name in ("issuer", "evidence"):
        with closing(sqlite3.connect(p / (name + ".sqlite"))) as c, c:
            c.execute("CREATE TABLE current(op TEXT PRIMARY KEY, binding TEXT)")
            c.executemany(
                "INSERT INTO current VALUES(?,?)",
                [(operation_id(r), encode(r)) for r in rows],
            )
    with closing(connect(p / "receiver.sqlite")) as c:
        c.execute("CREATE TABLE accepted(op TEXT PRIMARY KEY, binding TEXT)")


@contextmanager
def transaction(p, issuer=None, evidence=None):
    with closing(connect(p / "spent.sqlite")) as c, c:
        for name, path in (
            ("rx", p / "receiver.sqlite"),
            ("issuer", issuer or p / "issuer.sqlite"),
            ("evidence", evidence or p / "evidence.sqlite"),
        ):
            c.execute(
                f"ATTACH DATABASE ? AS {name}", (path.resolve().as_uri() + "?mode=rw",)
            )
        for name in ("main", "rx", "issuer", "evidence"):
            if (
                c.execute(f"PRAGMA {name}.journal_mode").fetchone()[0] != "delete"
                or c.execute(f"PRAGMA {name}.synchronous").fetchone()[0] < 2
            ):
                raise ValueError("full synchronous rollback journals required")
        c.execute("BEGIN IMMEDIATE")
        yield c


def check(c, row):
    op = operation_id(row)
    a, b = [
        c.execute(f"SELECT binding FROM {name}.current WHERE op=?", (op,)).fetchone()
        for name in ("issuer", "evidence")
    ]
    if not a or not b:
        return "unknown"
    if a != b:
        return "disagreement"
    return "current" if a == (encode(row),) else "stale"


def replace(p, old, new):
    """Trusted compare-and-swap; cancellation cannot be superseded."""
    if (
        old[:5] != new[:5]
        or new[5] < old[5]
        or new[8] != old[8] + 1
        or old[7] != "final"
        or new[7] not in ("cancelled", "final")
    ):
        return "invalid"
    with transaction(p) as c:
        op = operation_id(old)
        status = check(c, old)
        if status != "current":
            return status
        if any(
            c.execute(f"SELECT 1 FROM {table} WHERE op=?", (op,)).fetchone()
            for table in ("spent", "rx.accepted", "rx.journal", "rx.effects")
        ):
            return "terminal"
        for name in ("issuer", "evidence"):
            c.execute(
                f"UPDATE {name}.current SET binding=? WHERE op=?", (encode(new), op)
            )
    return "replaced"


def receive(p, row, *, issuer=None, evidence=None, cut=None):
    if row[7] not in ("cancelled", "final") or not row[4]:
        return "invalid"
    op = operation_id(row)
    try:
        with transaction(p, issuer, evidence) as c:
            status = check(c, row)
            if status != "current":
                return status
            head, action = row[4], row[7]
            record = (op, head, action, digest(["terminal", op, head, action]))
            spent = c.execute("SELECT * FROM spent WHERE op=?", (op,)).fetchone()
            accepted = c.execute(
                "SELECT binding FROM rx.accepted WHERE op=?", (op,)
            ).fetchone()
            journal = c.execute("SELECT * FROM rx.journal WHERE op=?", (op,)).fetchall()
            effects = c.execute(
                "SELECT head FROM rx.effects WHERE op=?", (op,)
            ).fetchall()
            if spent or accepted or journal or effects:
                if (
                    spent == record
                    and accepted == (encode(row),)
                    and journal == [record]
                    and effects == ([(head,)] if action == "final" else [])
                ):
                    return "retry"
                return "diverged"
            c.execute("INSERT INTO spent VALUES(?,?,?,?)", record)
            c.execute("INSERT INTO rx.accepted VALUES(?,?)", (op, encode(row)))
            c.execute("INSERT INTO rx.journal VALUES(?,?,?,?)", record)
            if action == "final":
                c.execute("INSERT INTO rx.effects VALUES(?,?)", (op, head))
            if cut == "effect":
                c.rollback()
                return "interrupted"
    except sqlite3.OperationalError as exc:
        if exc.sqlite_errorcode == sqlite3.SQLITE_CANTOPEN:
            return "unavailable"
        raise
    return "ack_lost" if cut == "ack" else "accepted"
