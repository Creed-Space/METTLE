"""One reversible draft per batch. Trusted channels, independent transactions."""

from time import monotonic_ns

from evaluation.decoder_study import digest
from evaluation.sender_outbox import ROUTES

SENDER = """
CREATE TABLE decisions(batch TEXT PRIMARY KEY,receipt TEXT,outcome TEXT,at_ns INTEGER);
"""
RECEIVER = """
CREATE TABLE drafts(batch TEXT PRIMARY KEY,receipt TEXT,payload TEXT,at_ns INTEGER);
CREATE TABLE resolved(batch TEXT PRIMARY KEY,receipt TEXT,outcome TEXT,status TEXT,at_ns INTEGER);
CREATE TABLE applied(batch TEXT PRIMARY KEY,payload TEXT,at_ns INTEGER);
"""


def binding(batch, token, request):
    return digest(["prepared", batch, token, request])


def prepare(db, batch, token, request):
    receipt = binding(batch, token, request)
    with db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute(
            "SELECT 1 FROM stops WHERE batch=? UNION ALL SELECT 1 FROM resolved WHERE batch=?",
            (batch, batch),
        ).fetchone():
            return None
        db.execute(
            "INSERT INTO drafts VALUES (?,?,?,?) ON CONFLICT(batch) DO NOTHING",
            (batch, receipt, token, monotonic_ns()),
        )
        return lookup(db, batch, token, request)


def lookup(db, batch, token, request):
    row = db.execute(
        "SELECT receipt,payload FROM drafts WHERE batch=?", (batch,)
    ).fetchone()
    if row == (binding(batch, token, request), token):
        return row[0]
    return None


def finalise(db, batch, token, request, receipt):
    if receipt != binding(batch, token, request):
        return None
    with db:
        db.execute("BEGIN IMMEDIATE")
        existing = db.execute(
            "SELECT receipt,outcome FROM decisions WHERE batch=?", (batch,)
        ).fetchone()
        if existing:
            return existing if existing[0] == receipt else None
        events = dict(
            db.execute("SELECT kind,body FROM intentions WHERE batch=?", (batch,))
        )
        if events.get("grant") != token:
            return None
        if "withdraw" in events:
            outcome = "abort"
        else:
            proofs = set(
                db.execute(
                    "SELECT route,proof FROM acks WHERE batch=? AND kind='grant'",
                    (batch,),
                )
            )
            if events != {"grant": token} or proofs != {
                (r, digest([batch, "grant", token, r])) for r in ROUTES
            }:
                return None
            if not db.execute(
                "SELECT 1 FROM closed WHERE batch=?", (batch,)
            ).fetchone():
                return None
            outcome = "commit"
        db.execute(
            "INSERT INTO decisions VALUES (?,?,?,?)",
            (batch, receipt, outcome, monotonic_ns()),
        )
        return receipt, outcome


def settle(db, batch, token, request, reply):
    receipt = binding(batch, token, request)
    if reply not in ((receipt, "commit"), (receipt, "abort")):
        return "held"
    outcome = reply[1]
    with db:
        db.execute("BEGIN IMMEDIATE")
        prior = db.execute(
            "SELECT receipt,outcome FROM resolved WHERE batch=?", (batch,)
        ).fetchone()
        if prior:
            return "duplicate" if prior == reply else "held"
        if lookup(db, batch, token, request) != receipt:
            return "held"
        if outcome == "abort":
            status = "discarded"
        elif db.execute("SELECT 1 FROM stops WHERE batch=?", (batch,)).fetchone():
            status = "suppressed"
        else:
            db.execute(
                "INSERT INTO applied VALUES (?,?,?)", (batch, token, monotonic_ns())
            )
            status = "applied"
        db.execute(
            "INSERT INTO resolved VALUES (?,?,?,?,?)",
            (batch, receipt, outcome, status, monotonic_ns()),
        )
        db.execute("DELETE FROM drafts WHERE batch=?", (batch,))
        return status
