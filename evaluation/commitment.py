"""Synthetic sender decisions and receiver effects in separate transactions."""

from time import monotonic_ns

from evaluation.decoder_study import digest
from evaluation.sender_outbox import ROUTES

SENDER = """
CREATE TABLE commitments(batch TEXT PRIMARY KEY,token TEXT,request TEXT,proof TEXT UNIQUE,at_ns INTEGER);
"""
RECEIVER = """
CREATE TABLE permissions(batch TEXT PRIMARY KEY,token TEXT,request TEXT,proof TEXT);
CREATE TABLE executions(batch TEXT PRIMARY KEY,proof TEXT UNIQUE,at_ns INTEGER);
"""


def binding(batch, token, request):
    # Integrity binding only. The caller supplies an authenticated channel in the model.
    return digest(["one-use", batch, token, request])


def authorise(db, batch, token, request):
    """Retry the same request only while consent remains current."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        if not db.execute("SELECT 1 FROM closed WHERE batch=?", (batch,)).fetchone():
            return None
        if db.execute(
            "SELECT kind,body FROM intentions WHERE batch=?", (batch,)
        ).fetchall() != [("grant", token)]:
            return None
        acks = set(
            db.execute(
                "SELECT route,proof FROM acks WHERE batch=? AND kind='grant'", (batch,)
            )
        )
        if acks != {(r, digest([batch, "grant", token, r])) for r in ROUTES}:
            return None
        proof = binding(batch, token, request)
        db.execute(
            "INSERT INTO commitments VALUES (?,?,?,?,?) ON CONFLICT(batch) DO NOTHING",
            (batch, token, request, proof, monotonic_ns()),
        )
        if db.execute(
            "SELECT proof FROM commitments WHERE batch=?", (batch,)
        ).fetchone() != (proof,):
            return None
    return proof


def receive(db, batch, token, request, proof):
    if proof != binding(batch, token, request):
        return "rejected"
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "INSERT INTO permissions VALUES (?,?,?,?) ON CONFLICT(batch) DO NOTHING",
            (batch, token, request, proof),
        )
        row = db.execute(
            "SELECT proof FROM permissions WHERE batch=?", (batch,)
        ).fetchone()
    return "received" if row == (proof,) else "rejected"


def execute(db, batch, token, request):
    """Receiver only. A veto and the local effect serialize on this database."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM stops WHERE batch=?", (batch,)).fetchone():
            return "veto"
        proof = binding(batch, token, request)
        row = db.execute(
            "SELECT token,request,proof FROM permissions WHERE batch=?", (batch,)
        ).fetchone()
        if row != (token, request, proof):
            return "held"
        cur = db.execute(
            "INSERT INTO executions VALUES (?,?,?) ON CONFLICT(batch) DO NOTHING",
            (batch, proof, monotonic_ns()),
        )
        return "executed" if cur.rowcount else "duplicate"
