"""Single-store, single-batch research queue. Lanes are trusted by the harness."""

from contextlib import closing
import sqlite3
from evaluation.decoder_study import digest
from evaluation.finalisation import ballot
from evaluation.participation import scope

SCHEMA = """
CREATE TABLE inbox(id TEXT, kind TEXT, token TEXT, PRIMARY KEY(id,kind,token));
CREATE TABLE seals(id TEXT PRIMARY KEY, head TEXT);
CREATE TABLE delivered(id TEXT, kind TEXT, token TEXT, PRIMARY KEY(id,kind,token));
CREATE TABLE effects(id TEXT PRIMARY KEY, verdict TEXT);
CREATE TABLE audit(seq INTEGER PRIMARY KEY,id TEXT,op TEXT,token TEXT,result TEXT);
"""
VETO = ("withdraw", "decline", "pending")


def step(path, s, lane, op, value=None):
    key = s.case
    vote = ballot(s, value)
    token = vote[0] if vote else ""
    with closing(sqlite3.connect(path, timeout=20, isolation_level=None)) as db:
        db.execute("BEGIN IMMEDIATE")

        def records(table):
            return db.execute(
                f"SELECT kind,token FROM {table} WHERE id=? ORDER BY kind,token", (key,)
            ).fetchall()

        items = records("inbox")
        seal = db.execute("SELECT head FROM seals WHERE id=?", (key,)).fetchone()
        head = digest([scope(s), items])
        status = "held"
        if lane == "participation" and op in VETO:
            db.execute("INSERT OR IGNORE INTO inbox VALUES (?,?,?)", (key, op, ""))
            status = "late_veto" if seal else "veto"
        elif lane == "participation" and op == "close" and not seal:
            db.execute("INSERT INTO seals VALUES (?,?)", (key, head))
            status = "closed"
        elif (
            (lane, op) in (("participation", "grant"), ("review", "vote"))
            and vote
            and not seal
        ):
            db.execute("INSERT OR IGNORE INTO inbox VALUES (?,?,?)", (key, op, token))
            status = "queued"
        elif lane == "delivery" and (op, token) in items:
            db.execute(
                "INSERT OR IGNORE INTO delivered VALUES (?,?,?)", (key, op, token)
            )
            status = "delivered"
        elif lane == "consumer" and op == "consume" and vote and not s.withdrawn:
            if (
                seal == (head,)
                and items == [("grant", token), ("vote", token)]
                and records("delivered") == items
            ):
                cur = db.execute(
                    "INSERT INTO effects VALUES (?,?) ON CONFLICT(id) DO NOTHING",
                    (key, vote[1]),
                )
                if cur.rowcount:
                    status = "consumed"
        db.execute(
            "INSERT INTO audit(id,op,token,result) VALUES (?,?,?,?)",
            (key, lane + ":" + op, token, status),
        )
        db.execute("COMMIT")
        return status
