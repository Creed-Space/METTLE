"""Fixed-incarnation experiment. Atomic arm requires all files on one SQLite host."""

from contextlib import closing
import json

from evaluation.freshness import db, devices, history, mark, read
from evaluation.unanimous import record


class Abort(Exception):
    pass


def vote(p, paths, case, slot, inc, entry, *, atomic, after_check=None, cut=None):
    key = case[0]
    args = (key, slot, inc)
    entries = history(p, *args)
    if entries is None:
        return "missing"
    prior = mark(case, slot, inc, entries)
    if entry[0] <= len(entries):
        if read(paths, key, slot) != prior:
            return "unavailable"
        return (
            "retry"
            if entry[0] > 0 and entries[entry[0] - 1] == list(entry)
            else "conflict"
        )
    updated = entries + [entry]
    target = mark(case, slot, inc, updated)
    stores = devices(paths)
    if len(stores) != 3:
        return "withheld"
    for node, path in stores:
        with closing(db(path, node)) as c:
            current = c.execute(
                "SELECT inc,n,head FROM marks WHERE k=? AND slot=?", args[:2]
            ).fetchone()
            if current not in (prior, target):
                return "rejected"
    if after_check:
        after_check()
    try:
        with closing(db(p, "local")) as c, c:
            if atomic:
                for node, path in stores:
                    uri = (path / (node + ".sqlite")).resolve().as_uri() + "?mode=rw"
                    c.execute(f"ATTACH DATABASE ? AS {node}", (uri,))
                for name in ("main", "J", "K", "L"):
                    if (
                        c.execute(f"PRAGMA {name}.journal_mode").fetchone()[0]
                        != "delete"
                        or c.execute(f"PRAGMA {name}.synchronous").fetchone()[0] < 2
                    ):
                        raise ValueError(
                            "rollback journal and full synchronisation required"
                        )
            c.execute("BEGIN IMMEDIATE")
            row = c.execute(
                "SELECT entries FROM journals WHERE k=? AND slot=? AND inc=?", args
            ).fetchone()
            if not row or json.loads(row[0]) != entries:
                raise Abort("changed")
            for i, (node, path) in enumerate(stores, 1):
                if atomic:
                    current = c.execute(
                        f"SELECT inc,n,head FROM {node}.marks WHERE k=? AND slot=?",
                        args[:2],
                    ).fetchone()
                    if current == prior:
                        c.execute(
                            f"UPDATE {node}.marks SET inc=?,n=?,head=? WHERE k=? AND slot=?",
                            (*target, key, slot),
                        )
                        c.execute(
                            f"INSERT INTO {node}.transitions(k,slot,prior,inc,n,head) VALUES(?,?,?,?,?,?)",
                            (key, slot, json.dumps(prior), *target),
                        )
                    elif current != target:
                        raise Abort("fenced")
                elif not record(path, node, key, slot, prior, target):
                    raise Abort("fenced")
                if i == cut:
                    raise Abort("interrupted")
            c.execute(
                "UPDATE journals SET entries=? WHERE k=? AND slot=? AND inc=?",
                (json.dumps(updated), *args),
            )
    except Abort as exc:
        return str(exc)
    return "signed"
