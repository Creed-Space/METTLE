"""Repair a lagging original before invoking the strict recovery-only gate."""

import json
from evaluation import intent_reconstruction as gate
from evaluation.epoch_witness import locked
from evaluation.sender_intent import encode, operation_id, lookup, transaction


def repair(p, op, *, cut=False):
    with (
        locked(p / "digest.sqlite") as witness,
        locked(p / "intent.sqlite") as sender,
        locked(p / "online.sqlite") as online,
        locked(p / "minimum.sqlite") as receiver,
    ):
        if any(c is None for c in (witness, sender, online, receiver)):
            return "unavailable"
        pair = lookup(sender, op)
        x = online.execute("SELECT binding FROM authority WHERE op=?", (op,)).fetchone()
        y = receiver.execute(
            "SELECT binding FROM minimum WHERE op=? AND paused=0", (op,)
        ).fetchone()
        if not pair or not x or not y:
            return "missing"
        original, existing = pair
        if x == y:
            return "aligned"
        if x == (original,):
            target, table, raw = online, "authority", y[0]
        elif y == (original,):
            target, table, raw = receiver, "minimum", x[0]
        else:
            return "conflict"
        if existing is not None or not gate.corroborates(witness, op, raw):
            return "unverified"
        a, b = tuple(json.loads(original)), tuple(json.loads(raw))
        if (
            len(a) != 9
            or len(b) != 9
            or a[:5] != b[:5]
            or operation_id(b) != op
            or b[5] < a[5]
            or b[8] != a[8] + 1
            or b[7] not in ("final", "cancelled")
            or encode(b) != raw
        ):
            return "invalid"
        with transaction(p) as t:
            if any(
                t.execute(f"SELECT 1 FROM {name} WHERE op=?", (op,)).fetchone()
                for name in ("spent", "rx.accepted", "rx.journal", "rx.effects")
            ):
                return "terminal"
        target.execute(f"UPDATE {table} SET binding=? WHERE op=?", (raw, op))
        if cut:
            target.rollback()
            return "interrupted"
    return "repaired"
