"""Synthetic comparison: receiver fence vs serialised online spend permission."""

from contextlib import closing
import sqlite3

from evaluation import receiver_minimum as rx
from evaluation.epoch_witness import locked
from evaluation.receiver_freshness import encode, receive, transaction
from evaluation.spent_operation import operation_id


def enrol(p, rows):
    with closing(sqlite3.connect(p / "online.sqlite")) as c, c:
        c.execute("CREATE TABLE authority(op TEXT PRIMARY KEY,binding TEXT NOT NULL)")
        c.executemany(
            "INSERT INTO authority VALUES(?,?)",
            [(operation_id(a), encode(a)) for a in rows],
        )


def current(c, row):
    return c.execute(
        "SELECT binding FROM authority WHERE op=?", (operation_id(row),)
    ).fetchone() == (encode(row),)


def advance(p, a, b):
    if (
        a[:5] != b[:5]
        or b[5] < a[5]
        or b[8] != a[8] + 1
        or b[7] not in ("final", "cancelled")
    ):
        return "invalid"
    with locked(p / "online.sqlite") as c:
        if c is None:
            return "unavailable"
        if current(c, b):
            return "retained"
        if not current(c, a):
            return "conflict"
        op = operation_id(a)
        with transaction(p) as t:
            if any(
                t.execute(f"SELECT 1 FROM {table} WHERE op=?", (op,)).fetchone()
                for table in ("spent", "rx.accepted", "rx.journal", "rx.effects")
            ):
                return "terminal"
        c.execute("UPDATE authority SET binding=? WHERE op=?", (encode(b), op))
    return "retained"


def acknowledge(p, arm, a, b):
    # Trusted transport model: an ack carries the full binding, never just the operation.
    result = rx.sync(p, b) if arm == "barrier" else advance(p, a, b)
    return encode(b) if result == "retained" else result


def confirmed(ack, b):
    return ack == encode(b)


def spend(p, arm, row, *, connected=True, **views):
    if arm == "barrier":
        return rx.receive(p, row, **views)
    if not connected:
        return "offline"
    # No cached affirmative response can substitute for this lock.
    with locked(p / "online.sqlite") as c:
        if c is None:
            return "unavailable"
        if not current(c, row):
            return "obsolete"
        return receive(p, row, **views)
