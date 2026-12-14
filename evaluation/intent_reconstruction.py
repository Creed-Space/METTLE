"""Recovery-only gate for a known lost replacement. Never authorises an original."""

from contextlib import closing, nullcontext
import hashlib
import json
import sqlite3

from evaluation import sender_intent as s
from evaluation.epoch_witness import locked


def fingerprint(raw):
    return hashlib.sha256(raw.encode()).hexdigest()


def witness(p, rows):
    with closing(sqlite3.connect(p / "digest.sqlite")) as c, c:
        c.execute("CREATE TABLE latest(op TEXT PRIMARY KEY, digest TEXT NOT NULL)")
        c.executemany(
            "INSERT INTO latest VALUES(?,?)",
            [(s.operation_id(b), fingerprint(s.encode(b))) for b in rows],
        )


def corroborates(c, op, raw):
    return c is not None and c.execute(
        "SELECT digest FROM latest WHERE op=?", (op,)
    ).fetchone() == (fingerprint(raw),)


def restore(p, op, *, anchored=True, cut=False):
    # Release the sender lock last among the three decision stores.
    with (
        locked(p / "digest.sqlite") if anchored else nullcontext() as w,
        locked(p / "intent.sqlite") as sender,
        locked(p / "online.sqlite") as online,
        locked(p / "minimum.sqlite") as receiver,
    ):
        if sender is None or online is None or receiver is None:
            return "unavailable"
        pair = s.lookup(sender, op)
        x = online.execute("SELECT binding FROM authority WHERE op=?", (op,)).fetchone()
        y = receiver.execute(
            "SELECT binding FROM minimum WHERE op=? AND paused=0", (op,)
        ).fetchone()
        if not pair or not x or not y:
            return "missing"
        if x != y:
            return "disagreement"
        original, existing = pair
        raw = x[0]
        a, b = tuple(json.loads(original)), tuple(json.loads(raw))
        if (
            a[:5] != b[:5]
            or s.operation_id(b) != op
            or b[5] < a[5]
            or b[8] != a[8] + 1
            or b[7] not in ("final", "cancelled")
            or s.encode(b) != raw
        ):
            return "not_successor"
        if anchored and not corroborates(w, op, raw):
            return "unverified"
        if existing is not None:
            return "retained" if existing == raw else "conflict"
        with s.transaction(p) as t:
            if any(
                t.execute(f"SELECT 1 FROM {table} WHERE op=?", (op,)).fetchone()
                for table in ("spent", "rx.accepted", "rx.journal", "rx.effects")
            ):
                return "terminal"
        sender.execute("UPDATE intents SET replacement=? WHERE op=?", (raw, op))
        if cut:
            sender.rollback()
            return "interrupted"
    return "restored"


def spend(p, row, *, anchored=True, **views):
    op = s.operation_id(row)
    with (
        locked(p / "digest.sqlite") if anchored else nullcontext() as w,
        locked(p / "intent.sqlite") as sender,
    ):
        if sender is None:
            return "unavailable"
        pair = s.lookup(sender, op)
        raw = s.encode(row)
        if not pair or pair[1] != raw:
            return "held"
        if anchored and not corroborates(w, op, raw):
            return "unverified"
        return s.dual.spend(p, row, **views)
