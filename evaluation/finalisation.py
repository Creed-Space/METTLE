"""Synthetic, single-store finalisation. Only the participation writer can grant."""

from contextlib import closing
import sqlite3

from evaluation.decoder_study import digest, LABELS
from evaluation.participation import scope

SCHEMA = """
CREATE TABLE gate(id TEXT PRIMARY KEY, rev INTEGER, state TEXT, approved TEXT);
CREATE TABLE votes(id TEXT, ballot TEXT, PRIMARY KEY(id,ballot));
CREATE TABLE effects(id TEXT PRIMARY KEY, rev INTEGER, verdict TEXT);
CREATE TABLE log(seq INTEGER PRIMARY KEY, id TEXT, op TEXT, requested INTEGER,
                 ballot TEXT, rev INTEGER, state TEXT, result TEXT);
"""


def ballot(s, value):
    if s.options:
        refs = s.references()
        if len(refs) != len(s.options) or value not in refs:
            return None
        meaning = refs[value]
    else:
        meaning = value
    if meaning not in LABELS[:3]:
        return None
    return digest([scope(s), value]), meaning


def apply(path, s, lane, op, revision=None, value=None):
    """Lane is assigned outside this simulation. Return status only after commit."""
    key = scope(s)
    vote = ballot(s, value)
    token = vote[0] if vote else None
    with closing(sqlite3.connect(path, timeout=20, isolation_level=None)) as db:
        db.execute("BEGIN IMMEDIATE")
        rev, state, approved = db.execute(
            "SELECT rev,state,approved FROM gate WHERE id=?", (s.case,)
        ).fetchone() or (0, "absent", None)
        result = "held"
        if lane == "participation":
            if op in ("pending", "withdraw", "decline") and state not in (
                "withdraw",
                "decline",
                op,
            ):
                rev, state, approved = rev + 1, op, None
                result = "blocked"
            elif (
                op == "grant"
                and state in ("absent", "grant")
                and type(revision) is int
                and revision == rev
                and vote
                and not s.withdrawn
            ):
                rev, state, approved = rev + 1, "grant", token
                result = "granted"
            if result != "held":
                db.execute(
                    "INSERT OR REPLACE INTO gate VALUES (?,?,?,?)",
                    (s.case, rev, state, approved),
                )
        elif lane == "review" and op == "submit" and vote:
            db.execute("INSERT OR IGNORE INTO votes VALUES (?,?)", (key, token))
            result = "recorded"
        elif (
            lane == "consumer"
            and op == "consume"
            and not s.withdrawn
            and state == "grant"
            and type(revision) is int
            and revision == rev
            and vote
            and token == approved
        ):
            votes = db.execute("SELECT ballot FROM votes WHERE id=?", (key,)).fetchall()
            if votes == [(approved,)]:
                cur = db.execute(
                    "INSERT INTO effects VALUES (?,?,?) ON CONFLICT(id) DO NOTHING",
                    (s.case, rev, vote[1]),
                )
                if cur.rowcount:
                    result = "consumed"
        db.execute(
            "INSERT INTO log(id,op,requested,ballot,rev,state,result) VALUES (?,?,?,?,?,?,?)",
            (key, lane + ":" + op, revision, token, rev, state, result),
        )
        db.execute("COMMIT")
        return result
