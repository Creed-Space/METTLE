"""Bounded per-incarnation vote log with three external freshness stores."""

from collections import Counter
from contextlib import closing
import json
import sqlite3

from evaluation.decoder_study import digest

STORE = """
CREATE TABLE marks(k TEXT,slot TEXT,inc TEXT,n INTEGER,head TEXT,PRIMARY KEY(k,slot));
CREATE TABLE transitions(id INTEGER PRIMARY KEY,k TEXT,slot TEXT,prior TEXT,inc TEXT,n INTEGER,head TEXT);
"""
LOCAL = """
CREATE TABLE journals(k TEXT,slot TEXT,inc TEXT,entries TEXT,PRIMARY KEY(k,slot,inc));
"""


def db(p, name):
    if name not in ("local", "J", "K", "L"):
        raise ValueError(name)
    return sqlite3.connect(
        (p / (name + ".sqlite")).resolve().as_uri() + "?mode=rw", uri=True, timeout=15
    )


def init(p):
    p.mkdir(exist_ok=True)
    for name in ("local", "J", "K", "L"):
        with closing(sqlite3.connect(p / (name + ".sqlite"))) as conn:
            conn.executescript(LOCAL if name == "local" else STORE)


def mark(case, slot, inc, entries):
    key, genesis, q = case
    root = genesis
    for i, (height, parent, target, roster) in enumerate(entries, 1):
        if height != i or parent != root or roster != "XYZ":
            raise ValueError("discontinuous history")
        root = target
    return inc, len(entries), digest([key, slot, genesis, q, entries])


def devices(paths):
    # One vote per external identity, regardless of retries.
    return [(node, paths[node]) for node in "JKL" if node in paths]


def read(paths, key, slot):
    values = Counter()
    for node, p in devices(paths):
        with closing(db(p, node)) as c:
            row = c.execute(
                "SELECT inc,n,head FROM marks WHERE k=? AND slot=?", (key, slot)
            ).fetchone()
            if row:
                values[row] += 1
    return next((v for v, n in values.items() if n >= 2), None)


def advance(paths, key, slot, previous, new):
    accepted = 0
    for node, p in devices(paths):
        with closing(db(p, node)) as c, c:
            c.execute("BEGIN IMMEDIATE")
            old = c.execute(
                "SELECT inc,n,head FROM marks WHERE k=? AND slot=?", (key, slot)
            ).fetchone()
            if old != previous:
                continue
            c.execute(
                "INSERT OR REPLACE INTO marks VALUES (?,?,?,?,?)", (key, slot, *new)
            )
            c.execute(
                "INSERT INTO transitions(k,slot,prior,inc,n,head) VALUES (?,?,?,?,?,?)",
                (key, slot, json.dumps(old), *new),
            )
            accepted += 1
    return accepted >= 2


def provision(p, case, slot):
    # Setup only. Never used for recovery.
    key = case[0]
    initial = mark(case, slot, "original", [])
    with closing(db(p, "local")) as c, c:
        c.execute(
            "INSERT INTO journals VALUES (?,?,?,?)", (key, slot, "original", "[]")
        )
    if not advance({n: p for n in "JKL"}, key, slot, None, initial):
        raise ValueError("bootstrap failed")


def history(p, key, slot, inc):
    with closing(db(p, "local")) as c:
        row = c.execute(
            "SELECT entries FROM journals WHERE k=? AND slot=? AND inc=?",
            (key, slot, inc),
        ).fetchone()
    return None if not row else json.loads(row[0])


def vote(p, paths, case, slot, inc, entry):
    key = case[0]
    with closing(db(p, "local")) as c, c:
        c.execute("BEGIN IMMEDIATE")
        row = c.execute(
            "SELECT entries FROM journals WHERE k=? AND slot=? AND inc=?",
            (key, slot, inc),
        ).fetchone()
        if not row:
            return "missing"
        entries = json.loads(row[0])
        expected = mark(case, slot, inc, entries)
        current = read(paths, key, slot)
        if current is None:
            return "unavailable"
        if current != expected:
            return "quarantine"
        if entry[0] <= len(entries):
            return (
                "retry"
                if entry[0] > 0 and entries[entry[0] - 1] == list(entry)
                else "conflict"
            )
        entries.append(entry)
        new = mark(case, slot, inc, entries)
        if not advance(paths, key, slot, expected, new):
            return "fenced"
        c.execute(
            "UPDATE journals SET entries=? WHERE k=? AND slot=? AND inc=?",
            (json.dumps(entries), key, slot, inc),
        )
    return "signed"


def replace(p, paths, case, slot, old, new, backup):
    """Restore independently supplied history; atomically fence the predecessor at a quorum."""
    key = case[0]
    if not new.startswith(old + "/") or not new[len(old) + 1 :]:
        return "invalid"
    if backup is None:
        return "missing"
    expected = mark(case, slot, old, backup)
    current = read(paths, key, slot)
    successor = mark(case, slot, new, backup)
    if current not in (expected, successor):
        return "quarantine"
    with closing(db(p, "local")) as c, c:
        c.execute(
            "INSERT OR IGNORE INTO journals VALUES (?,?,?,?)",
            (key, slot, new, json.dumps(backup)),
        )
        saved = c.execute(
            "SELECT entries FROM journals WHERE k=? AND slot=? AND inc=?",
            (key, slot, new),
        ).fetchone()
        if mark(case, slot, new, json.loads(saved[0])) != successor:
            return "quarantine"
    if current == successor:
        return "retry"
    if not advance(paths, key, slot, expected, successor):
        return "fenced"
    return "activated"
