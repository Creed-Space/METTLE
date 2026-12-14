"""Independent local monotonic heads for the synthetic incarnation registry."""

from contextlib import closing

from evaluation import incarnation as inc, failover
from evaluation.decoder_study import digest

REGISTRY = """
CREATE TABLE heads(k TEXT PRIMARY KEY, height INTEGER, parent TEXT, roster TEXT, root TEXT);
"""
WITNESS = """
CREATE TABLE heads(k TEXT PRIMARY KEY,height INTEGER,root TEXT);
CREATE TABLE history(k TEXT,height INTEGER,parent TEXT,root TEXT,roster TEXT,
                     PRIMARY KEY(k,height,root));
"""
INITIAL = "XYZ"


def make(db, k, height, parent, roster):
    slots = db.execute(
        "SELECT node,generation,active,seal FROM slots WHERE k=? ORDER BY node", (k,)
    ).fetchall()
    return height, parent, roster, digest([k, height, parent, roster, slots])


def current(db, k):
    row = db.execute(
        "SELECT height,parent,roster,root FROM heads WHERE k=?", (k,)
    ).fetchone()
    if row and make(db, k, *row[:3]) == row:
        return row
    return None


def read(p, node, k):
    with closing(inc.connect(p, node)) as db:
        return db.execute("SELECT height,root FROM heads WHERE k=?", (k,)).fetchone()


def sign(p, node, k, entry, seed=False):
    h, parent, roster, root = entry
    with closing(inc.connect(p, node)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        old = db.execute("SELECT height,root FROM heads WHERE k=?", (k,)).fetchone()
        if old == (h, root):
            return True
        if old is None:
            if not seed and (h != 0 or parent != ""):
                return False
        elif old != (h - 1, parent):
            return False
        db.execute(
            "INSERT INTO history VALUES (?,?,?,?,?)", (k, h, parent, root, roster)
        )
        db.execute("INSERT OR REPLACE INTO heads VALUES (?,?,?)", (k, h, root))
        return True


def save(db, k, entry):
    db.execute("INSERT OR REPLACE INTO heads VALUES (?,?,?,?,?)", (k, *entry))
    inc.log(db, k, "checkpoint", entry)


def bootstrap(p, k):
    inc.register(p, k)
    with inc.gate(p) as db:
        entry = make(db, k, 0, "", INITIAL)
        for n in INITIAL:
            if not sign(p, n, k, entry):
                raise ValueError("nonempty witness")
        save(db, k, entry)
        return entry


def matching(p, k, entry, online):
    return sorted(
        n
        for n in set(entry[2]).intersection(online)
        if read(p, n, k) == (entry[0], entry[3])
    )


def witnessed(p, k, pair, epoch, op, online, threshold, limit=None):
    with inc.gate(p) as db:
        prior = current(db, k)
        if prior is None:
            return "tampered"
        voters = matching(p, k, prior, online)
        if len(voters) < 2:
            return "no_read_quorum"
        if len(voters) < threshold:
            return "no_write_quorum"
        if (
            db.execute("SELECT 1 FROM pending WHERE k=?", (k,)).fetchone()
            and op != "withdraw"
        ):
            return "pending"
        nodes = inc.eligible(db, p, k, [(n, 1) for n in pair])
        if len(nodes) < 2:
            return "quarantine"
        result, history = failover.propose(p, k, nodes, epoch, op)
        inc.update(db, p, k, nodes)
        entry = make(db, k, prior[0] + 1, prior[3], prior[2])
        votes = [n for n in voters[:limit] if sign(p, n, k, entry)]
        inc.log(db, k, "attempt", entry, op, result, history, votes)
        if len(votes) < threshold:
            # Data files may have advanced. No certified use; require reconciliation.
            return "uncertified"
        save(db, k, entry)
        if history and "withdraw" in history:
            db.execute("DELETE FROM pending WHERE k=?", (k,))
        return result


def rotate(p, k, online, threshold):
    """Replace X with T once; require old quorum and both surviving members."""
    with inc.gate(p) as db:
        old = current(db, k)
        if not old or old[2] != INITIAL or "T" not in online or read(p, "T", k):
            return "quarantine"
        voters = matching(p, k, old, online)
        if not set("YZ").issubset(voters) or len(voters) < threshold:
            return "quarantine"
        new = make(db, k, old[0] + 1, old[3], "TYZ")
        if not all(sign(p, n, k, new) for n in voters):
            return "quarantine"
        if not sign(p, "T", k, new, seed=True):
            return "quarantine"
        save(db, k, new)
        return "replaced"
