"""Local transaction model for repairing checkpoint rows from an existing receipt."""

from contextlib import closing
import json

from evaluation.freshness import db, mark


class Interrupted(Exception):
    pass


def repair(folder, case, slot, inc, proposal, *, gate=None, cut=False):
    """Only the archive and stored journal can authenticate a proposed history."""
    key = case[0]
    target = mark(case, slot, inc, proposal)
    if gate:
        gate()
    try:
        with closing(db(folder, "local")) as c, c:
            for node in ("J", "K", "L", "archive"):
                uri = (folder / (node + ".sqlite")).resolve().as_uri() + "?mode=rw"
                c.execute(f"ATTACH DATABASE ? AS {node}", (uri,))
            for name in ("main", "J", "K", "L", "archive"):
                if (
                    c.execute(f"PRAGMA {name}.journal_mode").fetchone()[0] != "delete"
                    or c.execute(f"PRAGMA {name}.synchronous").fetchone()[0] < 2
                ):
                    raise ValueError(
                        "require full synchronisation and rollback journals"
                    )
            c.execute("BEGIN IMMEDIATE")
            row = c.execute(
                "SELECT entries FROM journals WHERE k=? AND slot=? AND inc=?",
                (key, slot, inc),
            ).fetchone()
            if (
                not proposal
                or not row
                or mark(case, slot, inc, json.loads(row[0])) != target
            ):
                return "local_mismatch"
            marks = {
                n: c.execute(
                    f"SELECT inc,n,head FROM {n}.marks WHERE k=? AND slot=?",
                    (key, slot),
                ).fetchone()
                for n in "JKL"
            }
            prefixes = [
                mark(case, slot, inc, proposal[:i]) for i in range(len(proposal) + 1)
            ]
            if target not in marks.values():
                return "no_survivor"
            if any(m not in prefixes for m in marks.values()):
                return "dissent"
            # The slot's entire archived sequence must agree, including incarnation.
            receipts = c.execute(
                "SELECT inc,n,head FROM archive.receipts WHERE k=? AND slot=? ORDER BY n",
                (key, slot),
            ).fetchall()
            if receipts != prefixes[1:]:
                return "uncorroborated"
            if all(m == target for m in marks.values()):
                return "retry"
            for node, previous in marks.items():
                if previous == target:
                    continue
                c.execute(
                    f"UPDATE {node}.marks SET inc=?,n=?,head=? WHERE k=? AND slot=?",
                    (*target, key, slot),
                )
                c.execute(
                    f"INSERT INTO {node}.transitions(k,slot,prior,inc,n,head) VALUES(?,?,?,?,?,?)",
                    (key, slot, json.dumps(previous), *target),
                )
                if cut:
                    raise Interrupted
    except Interrupted:
        return "interrupted"
    return "repaired"
