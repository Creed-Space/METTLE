"""Synthetic independent confirmation at release, after single-survivor repair."""

from contextlib import closing
import json
import sqlite3
from uuid import uuid4
from evaluation import single_survivor as r
from evaluation.delivery_receipt import readonly
from evaluation.epoch_witness import locked

STORES = (("online", "authority", "minimum"), ("minimum", "minimum", "online"))


def trace(p):
    # Installed only for the repair phase. The target transaction owns its receipt.
    for target, table, source in STORES:
        with locked(p / (target + ".sqlite")) as c:
            c.execute(
                "CREATE TABLE repairs(op TEXT PRIMARY KEY, source, target, prior, copied, id TEXT UNIQUE)"
            )
            c.execute(f"""CREATE TRIGGER trace_repair AFTER UPDATE OF binding ON {table}
                WHEN NEW.binding != OLD.binding BEGIN
                INSERT INTO repairs VALUES(NEW.op,'{source}','{target}',OLD.binding,NEW.binding,hex(randomblob(16)));
                END""")


def provenance(p, row):
    op = r.operation_id(row)
    found = []
    for target, _, source in STORES:
        with closing(readonly(p / (target + ".sqlite"))) as c:
            if not c.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='repairs'"
            ).fetchone():
                return None
            item = c.execute(
                "SELECT source,target,prior,copied,id FROM repairs WHERE op=?", (op,)
            ).fetchone()
            if item:
                if item[:2] != (source, target) or item[3] != r.encode(row):
                    return None
                found.append(item)
    if len(found) != 1:
        return None
    source, target, prior, copied, identity = found[0]
    with closing(readonly(p / "intent.sqlite")) as c:
        if r.lookup(c, op) != (prior, copied):
            return None
    return r.gate.fingerprint(r.encode([op, source, target, prior, copied, identity]))


def enrol(path, rows):
    with closing(sqlite3.connect(path)) as c, c:
        c.execute("CREATE TABLE current(op TEXT PRIMARY KEY, binding TEXT NOT NULL)")
        c.executemany(
            "INSERT INTO current VALUES(?,?)",
            [(r.operation_id(b), r.encode(b)) for b in rows],
        )


def answer(c, op, proof, nonce):
    item = c.execute("SELECT binding FROM current WHERE op=?", (op,)).fetchone()
    if not item:
        return None
    return (op, proof, nonce, json.loads(item[0])[8], r.gate.fingerprint(item[0]))


def release(p, row, *, replay=None, between=None):
    # Trusted local transport. A fresh challenge alone cannot prove current state.
    op = r.operation_id(row)
    proof = provenance(p, row)
    if not proof:
        return "untraced"
    nonce = uuid4().hex
    path = p / "fresh.sqlite"
    with locked(path) as c:
        if c is None:
            return "offline"
        reply = answer(c, op, proof, nonce) if replay is None else replay
    if reply is None:
        return "unknown"
    if reply[:3] != (op, proof, nonce):
        return "replay"
    if reply[3:] != (row[8], r.gate.fingerprint(r.encode(row))):
        return "superseded"
    if between:
        between()
    with locked(path) as c:
        if c is None:
            return "offline"
        if answer(c, op, proof, nonce) != reply or provenance(p, row) != proof:
            return "changed"
        return r.gate.spend(p, row)
