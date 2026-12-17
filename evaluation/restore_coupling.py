"""SQLite recovery operators and a reader that receives no schedule labels."""

from contextlib import closing
from functools import lru_cache
import json
import sqlite3

from evaluation import copy_guard as cg
from evaluation.evidence import require
from evaluation.publication_authority_study import backup

OPERATORS = (
    "file",
    "holder",
    "table",
    "rows",
    "cancel_rows",
    "spend_rows",
    "one_pair",
    "payload",
    "holder_payload",
    "probes",
    "vacuum",
    "abort",
    "return",
)


def build(path, banks):
    require(not path.exists())
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
        CREATE TABLE probes(holder PRIMARY KEY, token);
        CREATE TABLE records(holder,job,packet,marker,PRIMARY KEY(holder,job));
        """)
        for name, (token, sentinel, rows) in banks.items():
            db.execute("INSERT INTO probes VALUES(?,?)", (name, token))
            db.execute("INSERT INTO records VALUES(?,'',NULL,?)", (name, sentinel))
            db.executemany(
                "INSERT INTO records VALUES(?,?,?,?)", [(name, *r) for r in rows]
            )
        db.commit()


def restore(source, target, operator, holder, cohorts):
    require(operator in OPERATORS)
    if operator == "file":
        backup(source, target)
        return
    with closing(sqlite3.connect(target)) as db:
        if operator == "vacuum":
            db.execute("VACUUM")
            return
        with closing(
            sqlite3.connect(
                source.resolve().as_uri() + "?immutable=1&mode=ro", uri=True
            )
        ) as old:
            db.execute("BEGIN IMMEDIATE")
            for n, token in old.execute("SELECT * FROM probes"):
                if operator == "probes" or (operator == "holder" and holder == n):
                    db.execute("UPDATE probes SET token=? WHERE holder=?", (token, n))
            for n, j, packet, marker in old.execute("SELECT * FROM records"):
                if operator in ("holder", "holder_payload") and n != holder:
                    continue
                if not j and operator not in ("holder", "table", "probes"):
                    continue
                if operator in cohorts and j not in cohorts[operator]:
                    continue
                if operator in ("payload", "holder_payload", "return"):
                    db.execute(
                        "UPDATE records SET packet=? WHERE holder=? AND job=?",
                        (packet, n, j),
                    )
                elif operator == "probes":
                    db.execute(
                        "UPDATE records SET marker=? WHERE holder=? AND job=?",
                        (marker, n, j),
                    )
                else:
                    db.execute(
                        "UPDATE records SET packet=?,marker=? WHERE holder=? AND job=?",
                        (packet, marker, n, j),
                    )
            if operator == "abort":
                require(db.total_changes > 0)
                db.rollback()
            else:
                db.commit()


@lru_cache(None)
def verify(key, packet):
    body = cg.verify(
        cg.Ed25519PublicKey.from_public_bytes(key),
        "minimum-decision-v1",
        json.loads(packet),
    )
    require(body and len(body) == 5)
    return body


def observe(files, public):
    """Read actual records via new handles. Discard file membership before scoring."""
    probes, sentinels, markers, decisions = {}, {}, {}, {}
    for p in files:
        with closing(
            sqlite3.connect(p.resolve().as_uri() + "?mode=ro", uri=True)
        ) as db:
            require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)])
            for n, token in db.execute("SELECT * FROM probes"):
                require(n not in probes)
                probes[n] = token
            for n, j, packet, marker in db.execute("SELECT * FROM records"):
                if not j:
                    sentinels[n] = marker
                else:
                    require(
                        verify(public[n], packet)[:2] == [n, j]
                        and (n, j) not in decisions
                    )
                    decisions[n, j] = packet
                    markers[n, j] = marker
    require(probes.keys() == sentinels.keys() == public.keys())
    return probes, sentinels, markers, decisions


def compare(before, after):
    require(
        all(old.keys() == new.keys() for old, new in zip(before, after, strict=True))
    )
    pairs = before[-1].keys()
    delta = {}
    for index, label in enumerate(("table_probe", "sentinel", "adjacent", "record")):
        old, new = before[index], after[index]
        changed = {k for k in old if old[k] != new[k]}
        delta[label] = {
            pair for pair in pairs if (pair[0] if index < 2 else pair) in changed
        }
    return delta
