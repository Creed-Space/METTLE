"""Experimental three-store write gate. Only locally completed votes are readable receipts."""

from contextlib import closing
import json

from evaluation.freshness import db, devices, mark, read


def record(p, node, key, slot, prior, target):
    with closing(db(p, node)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT inc,n,head FROM marks WHERE k=? AND slot=?", (key, slot)
        ).fetchone()
        if row == target:
            return True
        if row != prior:
            return False
        conn.execute(
            "UPDATE marks SET inc=?,n=?,head=? WHERE k=? AND slot=?",
            (*target, key, slot),
        )
        conn.execute(
            "INSERT INTO transitions(k,slot,prior,inc,n,head) VALUES (?,?,?,?,?,?)",
            (key, slot, json.dumps(prior), *target),
        )
    return True


def vote(p, paths, case, slot, inc, entry, cut=None):
    key = case[0]
    with closing(db(p, "local")) as c, c:
        c.execute("BEGIN IMMEDIATE")
        row = c.execute(
            "SELECT entries FROM journals WHERE k=? AND slot=? AND inc=?",
            (key, slot, inc),
        ).fetchone()
        if row is None:
            return "missing"
        entries = json.loads(row[0])
        prior = mark(case, slot, inc, entries)
        current = read(paths, key, slot)
        if current is None:
            return "unavailable"
        if entry[0] <= len(entries):
            if current != prior:
                return "quarantine"
            return (
                "retry"
                if entry[0] > 0 and entries[entry[0] - 1] == list(entry)
                else "conflict"
            )
        entries.append(entry)
        target = mark(case, slot, inc, entries)
        # A majority at target can be an unfinished write. Recheck all stores.
        if current not in (prior, target):
            return "quarantine"
        stores = devices(paths)
        if len(stores) != 3:
            return "withheld"
        for i, (node, path) in enumerate(stores, 1):
            if not record(path, node, key, slot, prior, target):
                return "fenced"
            if i == cut:
                return "interrupted"
        c.execute(
            "UPDATE journals SET entries=? WHERE k=? AND slot=? AND inc=?",
            (json.dumps(entries), key, slot, inc),
        )
    return "signed"
