"""Bounded whole-history ballot experiment. Three independent durable voters."""

from contextlib import closing
import json
import sqlite3

SCHEMA = """
CREATE TABLE voter(k TEXT PRIMARY KEY,promise INTEGER,accepted INTEGER,history TEXT);
CREATE TABLE audit(id INTEGER PRIMARY KEY,k TEXT,phase TEXT,epoch INTEGER,history TEXT);
"""
NODES = "ABC"


def connect(folder, node):
    if node not in tuple(NODES):
        raise ValueError(node)
    return sqlite3.connect(
        (folder / (node + ".sqlite")).resolve().as_uri() + "?mode=rw",
        uri=True,
        timeout=15,
    )


def vote(folder, node, key, epoch, proposal=None):
    """A promise and its returned prior vote are one local transaction."""
    with closing(connect(folder, node)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        promised, accepted, raw = db.execute(
            "SELECT promise,accepted,history FROM voter WHERE k=?", (key,)
        ).fetchone() or (0, 0, "[]")
        if proposal is None:
            if epoch <= promised:
                return None
            phase = "promise"
        else:
            if epoch != promised or accepted == epoch:
                return None
            accepted, raw = epoch, json.dumps(proposal)
            phase = "accept"
        db.execute(
            "INSERT OR REPLACE INTO voter VALUES (?,?,?,?)", (key, epoch, accepted, raw)
        )
        db.execute(
            "INSERT INTO audit(k,phase,epoch,history) VALUES (?,?,?,?)",
            (key, phase, epoch, raw),
        )
        return accepted, tuple(json.loads(raw))


def prepare(folder, key, nodes, epoch, quorum=2):
    replies = [
        v
        for node in dict.fromkeys(nodes)
        if (v := vote(folder, node, key, epoch)) is not None
    ]
    if len(replies) < quorum:
        return None
    top = max(n for n, _ in replies)
    values = {v for n, v in replies if n == top}
    if len(values) != 1:
        raise ValueError("conflicting history at one ballot")
    return values.pop()


def accept(folder, key, nodes, epoch, history, quorum=2):
    return (
        sum(
            vote(folder, node, key, epoch, history) is not None
            for node in dict.fromkeys(nodes)
        )
        >= quorum
    )


def extend(history, operation):
    if operation == "sync" or operation in history or "withdraw" in history:
        return history
    if operation != "withdraw" and not operation.startswith("use:"):
        raise ValueError(operation)
    return (*history, operation)


def propose(folder, key, nodes, epoch, operation, quorum=2, deliver=None):
    base = prepare(folder, key, nodes, epoch, quorum)
    if base is None:
        return "held", None
    history = extend(base, operation)
    if not accept(
        folder, key, deliver if deliver is not None else nodes, epoch, history, quorum
    ):
        return "unknown", None
    if operation == "sync":
        return "synced", history
    if operation in base:
        return "duplicate", history
    if history == base:
        return "blocked", history
    return "ack", history
