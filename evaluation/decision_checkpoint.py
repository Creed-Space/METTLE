"""A separately committed claim and a confirmed decision are different records."""

from contextlib import closing
import sqlite3

from evaluation import grant_witness as grant
from evaluation.archive_floor import lookup
from evaluation.delivery_receipt import readonly
from evaluation.epoch_witness import locked, tip
from evaluation.freshness import mark
from evaluation.retained_finalisation import KEY


def enrol(path, folder):
    """Trusted initialisation from witnessed grants only, never during replay."""
    with closing(readonly(folder / "witness.sqlite")) as src:
        rows = src.execute("SELECT * FROM issued").fetchall()
    with closing(sqlite3.connect(path)) as c, c:
        c.execute(
            "CREATE TABLE checkpoints(k,slot,inc,n,head,epoch,ticket,claim,confirmed,PRIMARY KEY(k,slot,inc,n))"
        )
        c.executemany("INSERT INTO checkpoints VALUES(?,?,?,?,?,?,?,NULL,0)", rows)


def inspect_local(folder, key, binding, result):
    # Read one consistent local snapshot. Reconciliation must never call the actuator.
    with closing(readonly(folder / "witness.sqlite")) as c:
        for name in ("archive", "receiver"):
            uri = (folder / (name + ".sqlite")).resolve().as_uri() + "?mode=ro"
            c.execute(f"ATTACH DATABASE ? AS {name}", (uri,))
        issued = c.execute(
            "SELECT head,epoch,ticket FROM issued WHERE " + KEY + " AND epoch=?",
            (*key, binding[1]),
        ).fetchone()
        if issued != binding:
            return "unwitnessed"
        decision = c.execute(
            "SELECT head,epoch,ticket,result FROM decisions WHERE " + KEY, key
        ).fetchone()
        state = c.execute(
            "SELECT head,epoch,ticket,state FROM archive.grants WHERE "
            + KEY
            + " AND epoch=?",
            (*key, binding[1]),
        ).fetchone()
        proof = c.execute(
            "SELECT head FROM archive.deliveries WHERE " + KEY, key
        ).fetchone()
        effect = c.execute(
            "SELECT head FROM receiver.effects WHERE " + KEY, key
        ).fetchone()
        if decision:
            expected = (binding[0],) if result == "final" else None
            if decision == state == (*binding, result) and effect == proof == expected:
                return "committed"
            return "diverged"
        if state != (*binding, "prepared") or proof or effect:
            return "diverged"
        if tip(c, key[:3]) != binding[1]:
            return "stale"
        return "prepared"


def decide(
    path,
    p,
    floor,
    case,
    slot,
    inc,
    entries,
    epoch,
    ticket,
    *,
    cancel=False,
    early=True,
    cut=None,
):
    """Only 'ack' reports success. 'uncertain' requires evidence from a committed branch."""
    _, n, head = mark(case, slot, inc, entries)
    key = (case[0], slot, inc, n)
    binding = (head, epoch, ticket)
    result = "cancelled" if cancel else "final"
    with locked(path) as c:
        if c is None:
            return "unavailable"
        row = c.execute(
            "SELECT head,epoch,ticket,claim,confirmed FROM checkpoints WHERE " + KEY,
            key,
        ).fetchone()
        if not row or row[:3] != binding:
            return "unbound"
        if row[3] not in (None, result):
            return "conflict"
        local = inspect_local(p, key, binding, result)
        if local == "committed":
            if row[4]:
                return "ack"
        elif local != "prepared":
            return local
        elif row[3]:
            return "diverged" if row[4] else "uncertain"
        else:
            if not cancel:
                with closing(readonly(floor)) as f:
                    if lookup(f, case, slot, inc) != (n, head):
                        return "fenced"
            if early:
                c.execute("UPDATE checkpoints SET claim=? WHERE " + KEY, (result, *key))
                c.commit()
                if cut == "claim":
                    return "claim_only"
                # No subsequent caller may execute an already claimed operation.
                c.execute("BEGIN IMMEDIATE")
                current = c.execute(
                    "SELECT head,epoch,ticket,claim,confirmed FROM checkpoints WHERE "
                    + KEY,
                    key,
                ).fetchone()
                if current != (*binding, result, 0):
                    return "changed"
            status = grant.decide(
                p / "witness.sqlite",
                p,
                floor,
                case,
                slot,
                inc,
                entries,
                epoch,
                ticket,
                cancel=cancel,
            )
            if status not in (result, "retry"):
                return status
            if cut == "publication":
                return "unpublished"
        c.execute(
            "UPDATE checkpoints SET claim=?,confirmed=1 WHERE " + KEY, (result, *key)
        )
    return "ack_lost" if cut == "ack" else "ack"
