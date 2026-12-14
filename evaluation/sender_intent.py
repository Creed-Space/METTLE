"""One replacement per synthetic operation. Lock order: intent, online, receiver, spend."""

from contextlib import closing
import json
import sqlite3
from evaluation import dual_authorisation as dual
from evaluation.epoch_witness import locked
from evaluation.receiver_freshness import encode, transaction
from evaluation.spent_operation import operation_id


def init(p, originals):
    with closing(sqlite3.connect(p / "intent.sqlite")) as c, c:
        c.execute(
            "CREATE TABLE intents(op TEXT PRIMARY KEY, original TEXT NOT NULL, replacement TEXT)"
        )
        c.executemany(
            "INSERT INTO intents VALUES(?,?,NULL)",
            [(operation_id(a), encode(a)) for a in originals],
        )


def lookup(c, op):
    return c.execute(
        "SELECT original,replacement FROM intents WHERE op=?", (op,)
    ).fetchone()


def record(p, a, b, *, cut=None):
    if (
        a[:5] != b[:5]
        or b[5] < a[5]
        or b[8] != a[8] + 1
        or b[7] not in ("final", "cancelled")
    ):
        return "invalid"
    op = operation_id(a)
    with locked(p / "intent.sqlite") as c:
        if c is None:
            return "unavailable"
        state = lookup(c, op)
        if state == (encode(a), encode(b)):
            return "retained"
        if state != (encode(a), None):
            return "conflict"
        with transaction(p) as t:
            if any(
                t.execute(f"SELECT 1 FROM {table} WHERE op=?", (op,)).fetchone()
                for table in ("spent", "rx.accepted", "rx.journal", "rx.effects")
            ):
                return "terminal"
        c.execute("UPDATE intents SET replacement=? WHERE op=?", (encode(b), op))
        if cut == "commit":
            c.rollback()
            return "interrupted"
    return "ack_lost" if cut == "ack" else "retained"


def dispatch(p, op, **schedule):
    """Replay only what was durably recorded, never an incoming grant."""
    with locked(p / "intent.sqlite") as c:
        if c is None:
            return "unavailable"
        pair = lookup(c, op)
        if not pair:
            return "unknown"
        a = tuple(json.loads(pair[0]))
        if pair[1] is None:
            return "original" if dual.matches(p, a) else "disagreement"
        b = tuple(json.loads(pair[1]))
        if dual.matches(p, b):
            return "confirmed"
        return dual.update(p, a, b, **schedule)


def spend(p, row, **views):
    with locked(p / "intent.sqlite") as c:
        if c is None:
            return "unavailable"
        pair = lookup(c, operation_id(row))
        if not pair:
            return "unknown"
        if (pair[0] if pair[1] is None else pair[1]) != encode(row):
            return "mismatch"
        return dual.spend(p, row, **views)
