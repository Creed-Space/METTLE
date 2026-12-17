"""Offline, serial recovery views for the publication-authority study."""

from contextlib import closing
from hashlib import sha256
import json
import sqlite3

from evaluation import publication_authority as authority
from evaluation.copy_guard import verify
from evaluation.evidence import require
from evaluation.write_history import canonical

DOMAIN = "operation-checkpoint-v1"
OPEN = ("open", None)
PENDING = ("pending", None)


def handle(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True)


def binding(entry):
    job, version, digest, key, ticket = entry
    return [job, version, digest, key.hex(), sha256(ticket.encode()).hexdigest()]


def observed(path):
    outcomes = authority.inspect(path)
    with closing(handle(path)) as db:
        return {
            row[0]: (binding(row), outcomes[row[0]][1:])
            for row in db.execute(
                "SELECT job,generation,digest,owner,ticket FROM grants"
            )
        }


def valid(value):
    state, receipt = value
    return (state in ("open", "pending", "cancelled") and receipt is None) or (
        state == "spent" and isinstance(receipt, str) and bool(receipt)
    )


def read(path, pk):
    result = {}
    with closing(handle(path)) as db:
        require(db.execute("PRAGMA integrity_check").fetchone() == ("ok",))
        for job, raw in db.execute("SELECT job,packet FROM book"):
            try:
                body = verify(pk, DOMAIN, json.loads(raw))
                if body and body[0][0] == job and valid(body[1]):
                    result[job] = (body[0], tuple(body[1]))
            except (ValueError, TypeError, IndexError, KeyError):
                pass
    return result


def register(path, entries, sign):
    require(not path.exists())
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE book(job TEXT PRIMARY KEY, packet BLOB NOT NULL)")
        db.executemany(
            "INSERT INTO book VALUES(?,?)",
            [(row[0], canonical(sign([binding(row), list(OPEN)]))) for row in entries],
        )
        db.commit()


def advance(path, pk, sign, changes, prior, abort=False):
    """One SQLite transaction per batch at this holder. Never recreate a missing job."""
    with closing(handle(path)) as db:
        db.execute("BEGIN IMMEDIATE")
        for job, (identity, value) in changes.items():
            require(identity[0] == job and valid(value) and value not in (OPEN, prior))
            require(prior == OPEN or (prior == PENDING and value != PENDING))
            old = db.execute("SELECT packet FROM book WHERE job=?", (job,)).fetchone()
            require(
                old
                and verify(pk, DOMAIN, json.loads(old[0])) == [identity, list(prior)]
            )
            packet = sign([identity, list(value)])
            require(verify(pk, DOMAIN, packet) == [identity, list(value)])
            db.execute("UPDATE book SET packet=? WHERE job=?", (canonical(packet), job))
        if not abort:
            db.commit()
        # Closing an uncommitted transaction models interruption of this write.


def reconcile(local, books, blanket=False):
    """No truth labels or evaluator archive enter this decision."""
    require(books)
    decisions = {}
    for j, record in local.items():
        state = record[1][0]
        decisions[j] = state if all(b.get(j) == record for b in books) else "hold"
    if blanket and "hold" in decisions.values():
        return dict.fromkeys(decisions, "hold")
    return decisions
