"""Synthetic receiver checkpoint. Only the separate control path may enrol or resume."""

from contextlib import closing
import json
import sqlite3

from evaluation import receiver_freshness as gate
from evaluation.epoch_witness import locked
from evaluation.spent_operation import operation_id


def init(p):
    with closing(sqlite3.connect(p / "minimum.sqlite")) as c:
        c.execute(
            "CREATE TABLE minimum(op TEXT PRIMARY KEY,binding TEXT NOT NULL,paused INTEGER NOT NULL)"
        )


def disconnect(p):
    with locked(p / "minimum.sqlite") as c:
        if c is None:
            return "unavailable"
        c.execute("UPDATE minimum SET paused=1")
    return "paused"


def compare(c, row):
    item = c.execute(
        "SELECT binding,paused FROM minimum WHERE op=?", (operation_id(row),)
    ).fetchone()
    if not item:
        return "unknown", False
    binding, paused = item
    old = tuple(json.loads(binding))
    if row[5] < old[5] or row[8] < old[8]:
        return "below", paused
    if row[:5] != old[:5] or (row[8] == old[8] and binding != gate.encode(row)):
        return "fork", paused
    return ("ahead" if row[8] > old[8] else "exact"), paused


def sync(p, row, *, cut=None):
    """Assumes independently current control input. Never called by receive."""
    if row[7] not in ("cancelled", "final") or not row[4]:
        return "invalid"
    with locked(p / "minimum.sqlite") as c:
        if c is None:
            return "unavailable"
        status, _ = compare(c, row)
        if status in ("below", "fork"):
            return status
        op = operation_id(row)
        with gate.transaction(p) as t:
            if any(
                t.execute(f"SELECT 1 FROM {table} WHERE op=?", (op,)).fetchone()
                for table in ("spent", "rx.journal", "rx.accepted", "rx.effects")
            ):
                return "terminal"
        c.execute(
            "INSERT OR REPLACE INTO minimum VALUES(?,?,0)", (op, gate.encode(row))
        )
        if cut == "commit":
            c.rollback()
            return "interrupted"
    return "ack_lost" if cut == "ack" else "retained"


def receive(p, row, **views):
    # Keep this lock through the underlying spend commit, including its authority checks.
    with locked(p / "minimum.sqlite") as c:
        if c is None:
            return "unavailable"
        status, paused = compare(c, row)
        if paused:
            return "paused"
        if status != "exact":
            return status
        return gate.receive(p, row, **views)
