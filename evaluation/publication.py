"""Fixed single pending position per witness. Three separate durable stores."""

from contextlib import closing
import json
import sqlite3

from evaluation.archive_floor import connect, create, lookup
from evaluation.freshness import mark


def init(p):
    p.mkdir()
    create(p / "floor.sqlite")
    with closing(sqlite3.connect(p / "sender.sqlite")) as c:
        c.execute(
            "CREATE TABLE pending(k,slot,inc,entries,ack,done,PRIMARY KEY(k,slot,inc))"
        )
    with closing(sqlite3.connect(p / "receiver.sqlite")) as c:
        c.execute(
            "CREATE TABLE effects(k,slot,inc,n,head,attempts,PRIMARY KEY(k,slot,inc,n))"
        )


def enqueue(p, case, slot, inc, entries):
    mark(case, slot, inc, entries)
    if len(entries) < 2:
        raise ValueError("requires an established predecessor")
    with closing(connect(p / "sender.sqlite")) as c, c:
        c.execute(
            "INSERT INTO pending VALUES(?,?,?,?,NULL,0)",
            (case[0], slot, inc, json.dumps(entries)),
        )


def deliver(p, identity, target):
    with closing(connect(p / "receiver.sqlite")) as c, c:
        c.execute("BEGIN IMMEDIATE")
        args = (*identity, target[0])
        old = c.execute(
            "SELECT head FROM effects WHERE k=? AND slot=? AND inc=? AND n=?", args
        ).fetchone()
        if old and old[0] != target[1]:
            return "conflict"
        c.execute(
            "INSERT INTO effects VALUES(?,?,?,?,?,1) ON CONFLICT(k,slot,inc,n) DO UPDATE SET attempts=attempts+1",
            (*args, target[1]),
        )
    return "duplicate" if old else "released"


def step(p, case, slot, inc, *, cut=None, authority=None):
    identity = (case[0], slot, inc)
    path = authority or p / "floor.sqlite"
    with closing(connect(p / "sender.sqlite")) as sender:
        row = sender.execute(
            "SELECT entries,ack,done FROM pending WHERE k=? AND slot=? AND inc=?",
            identity,
        ).fetchone()
        if not row:
            return "missing"
        raw, ack, done = row
        if done:
            return "complete"
        if cut == "intent":
            return "pending"
        entries = json.loads(raw)
        target = mark(case, slot, inc, entries)[1:]
        prior = mark(case, slot, inc, entries[:-1])[1:]
        try:
            conn = connect(path)
        except sqlite3.OperationalError:
            return "unavailable"
        with closing(conn) as floor:
            if ack is None:
                # A missing floor is never bootstrapped by a replay.
                with floor:
                    floor.execute("BEGIN IMMEDIATE")
                    current = lookup(floor, case, slot, inc)
                    if current == prior:
                        floor.execute(
                            "UPDATE floors SET n=?,head=? WHERE k=? AND slot=? AND inc=?",
                            (*target, *identity),
                        )
                        if cut == "uncommitted":
                            floor.rollback()
                            return "aborted"
                    elif current != target:
                        return "fenced"
                if cut == "persist":
                    return "published"
            elif ack != target[1]:
                return "invalid_ack"
            # Re-read after commit. Exclude publisher changes through receiver commit.
            with floor:
                floor.execute("BEGIN IMMEDIATE")
                if lookup(floor, case, slot, inc) != target:
                    return "fenced"
                with sender:
                    sender.execute("BEGIN IMMEDIATE")
                    updated = sender.execute(
                        "UPDATE pending SET ack=? WHERE k=? AND slot=? AND inc=? AND entries=? AND done=0 AND (ack IS NULL OR ack=?)",
                        (target[1], *identity, raw, target[1]),
                    )
                    if updated.rowcount != 1:
                        return "changed"
                if cut == "ack":
                    return "acknowledged"
                status = deliver(p, identity, target)
                if status == "conflict" or cut == "delivery":
                    return status
                with sender:
                    sender.execute(
                        "UPDATE pending SET done=1 WHERE k=? AND slot=? AND inc=? AND ack=?",
                        (*identity, target[1]),
                    )
                return status
