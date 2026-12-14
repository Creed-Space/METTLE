"""Research-only membership gate around the three-voter failover simulator."""

from contextlib import closing, contextmanager
import json
import sqlite3

from evaluation import failover
from evaluation.decoder_study import digest

REGISTRY = """
CREATE TABLE slots(k TEXT,node TEXT,generation INTEGER,active INTEGER,seal TEXT,
 PRIMARY KEY(k,node));
CREATE TABLE log(id INTEGER PRIMARY KEY,k TEXT,action TEXT,details TEXT);
"""
OUTBOX = "CREATE TABLE pending(k TEXT PRIMARY KEY);"


def connect(p, name):
    return sqlite3.connect(
        (p / (name + ".sqlite")).resolve().as_uri() + "?mode=rw", uri=True, timeout=15
    )


@contextmanager
def gate(p):
    # Serialise membership, sender cancellation and each ballot. The voter
    # files still commit separately: interrupted writes cause a seal mismatch.
    with closing(connect(p, "registry")) as db, db:
        db.execute(
            "ATTACH DATABASE ? AS sender",
            ((p / "outbox.sqlite").resolve().as_uri() + "?mode=rw",),
        )
        db.execute("BEGIN IMMEDIATE")
        yield db


def log(db, k, action, *args):
    db.execute(
        "INSERT INTO log(k,action,details) VALUES (?,?,?)",
        (k, action, json.dumps(args)),
    )


def state(p, k, node):
    with closing(failover.connect(p, node)) as db:
        return db.execute(
            "SELECT promise,accepted,history FROM voter WHERE k=?", (k,)
        ).fetchone()


def seal(k, node, generation, row):
    return digest([k, node, generation, row])


def register(p, k):
    with gate(p) as db:
        for n in failover.NODES:
            if state(p, k, n) is not None:
                raise ValueError("not a fresh slot")
            db.execute(
                "INSERT INTO slots VALUES (?,?,1,1,?)", (k, n, seal(k, n, 1, None))
            )


def retire(db, k, node, generation):
    changed = db.execute(
        "UPDATE slots SET generation=generation+1,active=0,seal=NULL WHERE k=? AND node=? AND generation=? AND active=1",
        (k, node, generation),
    )
    if changed.rowcount:
        log(db, k, "retired", node, generation)
        return generation + 1
    return None


def eligible(db, p, k, claims):
    nodes = {}
    for node, g in claims:
        row = db.execute(
            "SELECT generation,active,seal FROM slots WHERE k=? AND node=?", (k, node)
        ).fetchone()
        if not row or row[:2] != (g, 1):
            continue
        if row[2] != seal(k, node, g, state(p, k, node)):
            retire(db, k, node, g)
            continue
        nodes[node] = g
    return nodes


def update(db, p, k, nodes):
    for n, g in nodes.items():
        db.execute(
            "UPDATE slots SET seal=? WHERE k=? AND node=? AND generation=?",
            (seal(k, n, g, state(p, k, n)), k, n, g),
        )


def withdraw(p, k):
    with closing(connect(p, "outbox")) as db, db:
        db.execute("INSERT OR IGNORE INTO pending VALUES (?)", (k,))


def ballot(p, k, claims, epoch, op, deliver=None):
    with gate(p) as db:
        nodes = eligible(db, p, k, claims)
        pending = db.execute("SELECT 1 FROM pending WHERE k=?", (k,)).fetchone()
        if op == "withdraw" and not pending:
            raise ValueError("record intent first")
        if op.startswith("use:") and pending:
            result = ("pending", None)
        elif len(nodes) < 2:
            result = ("held", None)
        else:
            targets = None if deliver is None else [n for n in nodes if n in deliver]
            result = failover.propose(p, k, nodes, epoch, op, deliver=targets)
            update(db, p, k, nodes)
            if result[1] and "withdraw" in result[1]:
                db.execute("DELETE FROM pending WHERE k=?", (k,))
        log(db, k, "ballot", epoch, op, claims, nodes, result)
        return result


def admit(p, k, candidate, claims, epoch):
    node, g = candidate
    with gate(p) as db:
        row = db.execute(
            "SELECT generation,active FROM slots WHERE k=? AND node=?", (k, node)
        ).fetchone()
        if row != (g, 0):
            return "invalid"
        voters = eligible(db, p, k, claims)
        if len(voters) != 2:
            log(db, k, "quarantine", candidate, voters)
            return "quarantine"
        result, history = failover.propose(p, k, voters, epoch, "sync")
        update(db, p, k, voters)
        if result != "synced":
            return "quarantine"
        certified = (epoch, epoch, json.dumps(history))
        if any(state(p, k, n) != certified for n in voters):
            raise ValueError("no matching majority")
        with closing(failover.connect(p, node)) as replica, replica:
            replica.execute(
                "INSERT OR REPLACE INTO voter VALUES (?,?,?,?)", (k, *certified)
            )
        db.execute(
            "UPDATE slots SET active=1,seal=? WHERE k=? AND node=?",
            (seal(k, node, g, certified), k, node),
        )
        log(db, k, "admitted", candidate, voters, certified)
        return "admitted"
