"""Offline one-grant outbox. All three stores reside on the same host."""

from contextlib import closing
import sqlite3
from time import monotonic_ns

from evaluation.admission import cancel, compare, freeze, record
from evaluation.decoder_study import digest
from evaluation.producer_checkpoint import ROSTER, checkpoint

ROUTES = ("sink", "witness")
SCHEMA = """
CREATE TABLE intentions(batch TEXT,kind TEXT,body TEXT,at_ns INTEGER,
 PRIMARY KEY(batch,kind));
CREATE TABLE closed(batch TEXT PRIMARY KEY);
CREATE TABLE acks(batch TEXT,kind TEXT,route TEXT,proof TEXT,
 PRIMARY KEY(batch,kind,route));
"""


def connect(folder, name):
    return sqlite3.connect(
        (folder / (name + ".sqlite")).resolve().as_uri() + "?mode=rw",
        uri=True,
        timeout=15,
    )


def enqueue(db, batch, token=None):
    """A null token is a withdrawal, allowed even before grant or after close."""
    kind, body = ("withdraw", "withdraw") if token is None else ("grant", token)
    with db:
        db.execute("BEGIN IMMEDIATE")
        prior = db.execute(
            "SELECT body FROM intentions WHERE batch=? AND kind=?", (batch, kind)
        ).fetchone()
        if prior and prior == (body,):
            return "duplicate"
        if prior:
            kind, body = "withdraw", "withdraw"
        elif (
            token is not None
            and db.execute("SELECT 1 FROM closed WHERE batch=?", (batch,)).fetchone()
        ):
            return "closed"
        db.execute(
            "INSERT OR IGNORE INTO intentions VALUES (?,?,?,?)",
            (batch, kind, body, monotonic_ns()),
        )
        return kind


def seal(db, batch):
    with db:
        db.execute("INSERT OR IGNORE INTO closed VALUES (?)", (batch,))


def forward(db, batch, kind, body, route):
    if kind == "withdraw":
        cancel(db, batch)
    elif route == "witness":
        for source, value in (("grant", body), ("monitor", "ready")):
            if not record(db, batch, source, 1, value):
                return None
        if not all(freeze(db, batch, src) for src in ROSTER):
            return None
    else:
        with db:
            for source, values in (
                ("grant", [body]),
                ("monitor", ["ready"]),
                ("observer", []),
            ):
                for i, v in enumerate(values, 1):
                    db.execute(
                        "INSERT OR IGNORE INTO packets VALUES (?,?,?,?,?)",
                        (batch, source, "event", i, v),
                    )
                db.execute(
                    "INSERT OR IGNORE INTO packets VALUES (?,?,?,?,?)",
                    (batch, *checkpoint(batch, source, values)),
                )
    return digest([batch, kind, body, route])


def drain(folder, offline=(), lost=()):
    """One automatic retry pass over outstanding rows, withdrawals first."""
    with closing(connect(folder, "sender")) as db:
        pending = db.execute(
            "SELECT batch,kind,body FROM intentions ORDER BY kind DESC,at_ns"
        ).fetchall()
        for batch, kind, body in pending:
            for route in ROUTES:
                key = (batch, kind, route)
                if (
                    key in offline
                    or db.execute(
                        "SELECT 1 FROM acks WHERE batch=? AND kind=? AND route=?", key
                    ).fetchone()
                ):
                    continue
                try:
                    connection = connect(folder, route)
                except sqlite3.OperationalError as e:
                    if e.sqlite_errorcode == sqlite3.SQLITE_CANTOPEN:
                        continue
                    raise
                with closing(connection) as remote:
                    proof = forward(remote, batch, kind, body, route)
                if proof and key not in lost:
                    with db:
                        db.execute(
                            "INSERT OR IGNORE INTO acks VALUES (?,?,?,?)", (*key, proof)
                        )


def gate(db, batch, token):
    rows = db.execute(
        "SELECT kind,body FROM sender.intentions WHERE batch=?", (batch,)
    ).fetchall()
    if not db.execute("SELECT 1 FROM sender.closed WHERE batch=?", (batch,)).fetchone():
        return "open"
    if rows != [("grant", token)]:
        return "blocked"
    proofs = set(
        db.execute(
            "SELECT route,proof FROM sender.acks WHERE batch=? AND kind='grant'",
            (batch,),
        )
    )
    if proofs != {(r, digest([batch, "grant", token, r])) for r in ROUTES}:
        return "pending"
    return compare(db, batch, token)


def consume(folder, batch, token):
    with closing(connect(folder, "sink")) as db:
        for name in ("witness", "sender"):
            try:
                db.execute(
                    f"ATTACH DATABASE ? AS {name}",
                    ((folder / (name + ".sqlite")).resolve().as_uri() + "?mode=rw",),
                )
            except sqlite3.OperationalError as e:
                if e.sqlite_errorcode == sqlite3.SQLITE_CANTOPEN:
                    return "unavailable"
                raise
        with db:
            db.execute("BEGIN IMMEDIATE")
            result = gate(db, batch, token)
            if result == "ready":
                cur = db.execute(
                    "INSERT INTO effects VALUES (?,?,?) ON CONFLICT(batch) DO NOTHING",
                    (batch, token, monotonic_ns()),
                )
                result = "consumed" if cur.rowcount else "duplicate"
            db.execute("INSERT INTO audit(batch,result) VALUES (?,?)", (batch, result))
        return result
