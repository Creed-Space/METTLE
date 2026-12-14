"""Offline independent admission witness and atomic local consumption."""

from contextlib import closing
import sqlite3
from time import monotonic_ns

from evaluation.decoder_study import digest
from evaluation.producer_checkpoint import ROSTER, checkpoint, evaluate

WITNESS = """
CREATE TABLE receipts(batch TEXT,source TEXT,n INTEGER,body TEXT, PRIMARY KEY(batch,source,n));
CREATE TABLE seals(batch TEXT,source TEXT,head TEXT,PRIMARY KEY(batch,source));
CREATE TABLE stops(batch TEXT PRIMARY KEY, at_ns INTEGER);
"""
SINK = """
CREATE TABLE packets(batch TEXT,source TEXT,kind TEXT,n INTEGER,body TEXT,
 PRIMARY KEY(batch,source,kind,n,body));
CREATE TABLE stops(batch TEXT PRIMARY KEY, at_ns INTEGER);
CREATE TABLE effects(batch TEXT PRIMARY KEY,token TEXT,at_ns INTEGER);
CREATE TABLE audit(seq INTEGER PRIMARY KEY,batch TEXT,result TEXT);
"""


def record(db, batch, source, n, body):
    """Retry same source sequence idempotently. Ack only after transaction exits."""
    if source not in ROSTER or type(n) is not int or n < 1 or type(body) is not str:
        raise ValueError("invalid event")
    with db:
        db.execute("BEGIN IMMEDIATE")
        found = db.execute(
            "SELECT body FROM receipts WHERE batch=? AND source=? AND n=?",
            (batch, source, n),
        ).fetchone()
        closed = db.execute(
            "SELECT 1 FROM seals WHERE batch=? AND source=?", (batch, source)
        ).fetchone()
        if (
            body in ("withdraw", "decline", "pending")
            or (found and found != (body,))
            or (closed and not found)
        ):
            db.execute(
                "INSERT OR IGNORE INTO stops VALUES (?,?)", (batch, monotonic_ns())
            )
        if not found and not closed:
            db.execute(
                "INSERT INTO receipts VALUES (?,?,?,?)", (batch, source, n, body)
            )
        elif found != (body,):
            return None
    return digest([batch, source, n, body])


def freeze(db, batch, source):
    if source not in ROSTER:
        raise ValueError("unknown source")
    with db:
        db.execute("BEGIN IMMEDIATE")
        rows = db.execute(
            "SELECT n,body FROM receipts WHERE batch=? AND source=? ORDER BY n",
            (batch, source),
        ).fetchall()
        if any(i != n for i, (n, _) in enumerate(rows, 1)):
            return False
        head = checkpoint(batch, source, [body for _, body in rows])[3]
        db.execute("INSERT OR IGNORE INTO seals VALUES (?,?,?)", (batch, source, head))
    return True


def cancel(db, batch):
    """Either store can register a veto even after both histories close."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("INSERT OR IGNORE INTO stops VALUES (?,?)", (batch, monotonic_ns()))


def compare(db, batch, token):
    if db.execute(
        "SELECT 1 FROM main.stops WHERE batch=? UNION ALL SELECT 1 FROM witness.stops WHERE batch=?",
        (batch, batch),
    ).fetchone():
        return "cancelled"
    expected = set()
    seals = dict(
        db.execute("SELECT source,head FROM witness.seals WHERE batch=?", (batch,))
    )
    if set(seals) != set(ROSTER):
        return "unsealed"
    for source in ROSTER:
        rows = db.execute(
            "SELECT n,body FROM witness.receipts WHERE batch=? AND source=? ORDER BY n",
            (batch, source),
        ).fetchall()
        final = checkpoint(batch, source, [v for _, v in rows])
        if seals[source] != final[3]:
            return "damaged"
        expected.add(final)
        expected.update((source, "event", n, v) for n, v in rows)
    seen = set(
        db.execute("SELECT source,kind,n,body FROM packets WHERE batch=?", (batch,))
    )
    if seen != expected:
        return "mismatch" if seen - expected else "incomplete"
    return evaluate(batch, token, seen)


def consume(sink, witness, batch, token):
    # No cached fallback. BEGIN IMMEDIATE serialises both stores through effect commit.
    with closing(
        sqlite3.connect(sink.resolve().as_uri() + "?mode=rw", uri=True, timeout=10)
    ) as db:
        try:
            db.execute(
                "ATTACH DATABASE ? AS witness",
                (witness.resolve().as_uri() + "?mode=rw",),
            )
        except sqlite3.OperationalError as e:
            if e.sqlite_errorcode == sqlite3.SQLITE_CANTOPEN:
                return "unavailable"
            raise
        with db:
            db.execute("BEGIN IMMEDIATE")
            result = compare(db, batch, token)
            if result == "ready":
                cur = db.execute(
                    "INSERT INTO effects VALUES (?,?,?) ON CONFLICT(batch) DO NOTHING",
                    (batch, token, monotonic_ns()),
                )
                result = "consumed" if cur.rowcount else "duplicate"
            db.execute("INSERT INTO audit(batch,result) VALUES (?,?)", (batch, result))
        return result
