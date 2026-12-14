"""Synthetic witness: immutable votes, separate learned certificates, pinned genesis."""

from contextlib import closing
import sqlite3
from evaluation.decoder_study import digest

SCHEMA = """
CREATE TABLE journal(k TEXT,i INTEGER,kind TEXT,h INTEGER,parent TEXT,root TEXT,
 roster TEXT,proof TEXT,link TEXT,PRIMARY KEY(k,i),UNIQUE(k,kind,h));
CREATE TABLE tips(k TEXT PRIMARY KEY,n INTEGER,link TEXT);
CREATE TRIGGER no_update BEFORE UPDATE ON journal BEGIN SELECT RAISE(ABORT,'immutable'); END;
CREATE TRIGGER no_delete BEFORE DELETE ON journal BEGIN SELECT RAISE(ABORT,'immutable'); END;
CREATE TRIGGER no_replace BEFORE INSERT ON journal
WHEN EXISTS(SELECT 1 FROM journal WHERE k=NEW.k AND (i=NEW.i OR (kind=NEW.kind AND h=NEW.h)))
BEGIN SELECT RAISE(ABORT,'immutable'); END;
"""


def connect(folder, node):
    if node not in tuple("XYZT"):
        raise ValueError(node)
    return sqlite3.connect(
        (folder / (node + ".sqlite")).resolve().as_uri() + "?mode=rw",
        uri=True,
        timeout=15,
    )


def init(folder):
    folder.mkdir(exist_ok=True)
    for node in "XYZT":
        with closing(sqlite3.connect(folder / (node + ".sqlite"))) as db:
            db.executescript(SCHEMA)


def state(db, node, key, genesis, q):
    """Validate both ancestry and the local chain before using any vote."""
    if q not in (2, 3):
        raise ValueError(q)
    tip = digest([key, node, genesis, q])
    count, height, root, roster = 0, 0, genesis, "XYZ"
    votes = {}
    learned = {}
    for row in db.execute(
        "SELECT i,kind,h,parent,root,roster,proof,link FROM journal WHERE k=? ORDER BY i",
        (key,),
    ):
        i, kind, h, parent, target, members, proof, link = row
        if (
            i != count + 1
            or digest([tip, *row[:-1]]) != link
            or (h, parent) != (height + 1, root)
        ):
            raise ValueError("broken chain")
        if members != roster and (roster, members) != ("XYZ", "TYZ"):
            raise ValueError("invalid transition")
        entry = (h, parent, target, members)
        if kind == "vote" and node in roster and not proof and h not in votes:
            votes[h] = entry
        elif kind == "learn" and len(set(proof)) >= q and set(proof) <= set(roster):
            if members != roster and not set("YZ") <= set(proof):
                raise ValueError("missing survivors")
            learned[h] = entry
            height, root, roster = h, target, members
        else:
            raise ValueError("invalid event")
        count, tip = i, link
    saved = db.execute("SELECT n,link FROM tips WHERE k=?", (key,)).fetchone()
    if saved != ((count, tip) if count else None):
        raise ValueError("incomplete journal")
    return count, tip, height, root, roster, votes, learned


def vote(folder, node, case, entry):
    return _append(folder, node, case, entry, "")


def _append(folder, node, case, entry, proof):
    key, genesis, q = case
    h, parent, target, members = entry
    with closing(connect(folder, node)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        i, tip, height, root, roster, votes, learned = state(db, node, *case)
        prior = learned if proof else votes
        if h in prior:
            return prior[h] == entry
        if (h, parent) != (height + 1, root) or (not proof and node not in roster):
            return False
        if members != roster and (roster, members) != ("XYZ", "TYZ"):
            return False
        if proof and (
            not set(proof) <= set(roster)
            or len(set(proof)) < q
            or (members != roster and not set("YZ") <= set(proof))
        ):
            return False
        row = (i + 1, "learn" if proof else "vote", h, parent, target, members, proof)
        link = digest([tip, *row])
        db.execute("INSERT INTO journal VALUES (?,?,?,?,?,?,?,?,?)", (key, *row, link))
        db.execute("INSERT OR REPLACE INTO tips VALUES (?,?,?)", (key, i + 1, link))
        return True


def certify(folder, case, entry, online, recipients):
    """Collect actual stored votes; caller cannot count a duplicate or a blank replacement."""
    voters = []
    for n in sorted(set(online)):
        with closing(connect(folder, n)) as db:
            if state(db, n, *case)[5].get(entry[0]) == entry:
                voters.append(n)
    if len(voters) < case[2] or not recipients:
        return False
    return all(_append(folder, n, case, entry, "".join(voters)) for n in recipients)
