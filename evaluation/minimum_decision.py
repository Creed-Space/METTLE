"""Signed per-operation minima for the local, serial recovery experiment."""

from contextlib import closing
from hashlib import sha256
import json
import sqlite3

from evaluation import copy_guard as cg, operation_checkpoint as cp
from evaluation.evidence import require
from evaluation.write_history import canonical

DOMAIN = "minimum-decision-v1"


def chain(record):
    binding, state = record
    require(cp.valid(state))
    history = [cp.OPEN]
    if state != cp.OPEN:
        history.append(cp.PENDING)
    if state not in (cp.OPEN, cp.PENDING):
        history.append(state)
    tips = []
    for i, item in enumerate(history):
        tips.append(
            sha256(canonical([DOMAIN, binding, i, tips[-1:], item])).hexdigest()
        )
    return tips


def read(db, name, pk):
    values = {}
    for job, packet in db.execute("SELECT job,packet FROM floors"):
        body = cg.verify(pk, DOMAIN, json.loads(packet))
        require(body and body[:2] == [name, job] and len(body) == 5)
        pos, digest, source = body[2:]
        require(
            type(pos) is int
            and 0 <= pos <= 2
            and len(digest) == 64
            and source in ("original", "refill")
        )
        values[job] = (pos, digest, source)
    return values


def write(path, name, key, records, *, initial=False, refill=False, abort=False):
    """Advance only along a matching prefix; neither rollback nor equal-height overwrite."""
    if initial:
        require(not path.exists() and not refill)
    changes = 0
    with closing(sqlite3.connect(path) if initial else cp.handle(path)) as db:
        if initial:
            db.execute("CREATE TABLE floors(job PRIMARY KEY,packet BLOB NOT NULL)")
        db.execute("BEGIN IMMEDIATE")
        prior = read(db, name, key.public_key())
        for job, record in records.items():
            require(job == record[0][0])
            tips = chain(record)
            pos = len(tips) - 1
            if initial:
                require(pos == 0)
            else:
                old, digest, _ = prior[job]
                require(old <= pos and digest == tips[old])
                if old == pos:
                    continue
                require(refill or old + 1 == pos)
            packet = cg.sign(
                key,
                DOMAIN,
                [name, job, pos, tips[-1], "refill" if refill else "original"],
            )
            db.execute(
                "INSERT OR REPLACE INTO floors VALUES(?,?)", (job, canonical(packet))
            )
            changes += 1
        if not abort:
            db.commit()
    return changes


def rules(record, points):
    tips = chain(record)
    numeric = bool(points) and all(p < len(tips) for p, _, _ in points)
    compatible = numeric and all(tips[p] == d for p, d, _ in points)
    original = compatible and any(
        p == len(tips) - 1 and s == "original" for p, _, s in points
    )
    return {"number": numeric, "digest": compatible, "original": original}
