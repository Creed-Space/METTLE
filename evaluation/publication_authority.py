"""Local destination. Only the receiving process has the authority-store interface."""

from contextlib import closing
from hashlib import sha256
from secrets import token_hex
import sqlite3

from evaluation.copy_guard import verify, Ed25519PublicKey
from evaluation.evidence import require

SCHEMA = """
CREATE TABLE grants(job TEXT PRIMARY KEY, generation INTEGER, digest TEXT, owner BLOB, ticket TEXT, state TEXT);
CREATE TABLE effects(job TEXT PRIMARY KEY, generation INTEGER, content BLOB, receipt TEXT UNIQUE);
"""
DOMAIN = "destination-publication-v1"


def create(path, entries):
    require(not path.exists())
    with closing(sqlite3.connect(path)) as db:
        db.executescript(SCHEMA)
        db.executemany("INSERT INTO grants VALUES (?,?,?,?,?,'open')", entries)
        db.commit()


def change(path, job, generation, action, barrier=None, replacement=None):
    """Trusted control plane, compare and change only the outstanding grant."""
    require(action in ("cancel", "replace"))
    require((action == "replace") == bool(replacement))
    with closing(sqlite3.connect(path)) as db:
        if barrier:
            barrier.wait(timeout=10)
        db.execute("BEGIN IMMEDIATE")
        result = db.execute(
            """UPDATE grants SET generation=generation+?, state=?,ticket=coalesce(?,ticket)
          WHERE job=? AND generation=? AND state='open'""",
            (
                int(action == "replace"),
                "open" if action == "replace" else "cancelled",
                replacement,
                job,
                generation,
            ),
        )
        db.commit()
        return result.rowcount == 1


class Destination:
    def __init__(self, path, mode):
        require(mode in ("bearer", "live"))
        self.path = path
        self.mode = mode

    def submit(self, grant, image, responder, *, interrupt=False, barrier=None):
        """Challenge belongs to this invocation, never supplied by the caller."""
        job, generation, digest, ticket = grant
        if sha256(image).hexdigest() != digest:
            return "wrong_image"
        challenge = [self.mode, *grant, token_hex(24)]
        proof = responder(challenge) if self.mode == "live" else None
        if interrupt == "before":
            return "interrupted"
        with closing(sqlite3.connect(self.path)) as db:
            if barrier:
                barrier.wait(timeout=10)
            db.execute("BEGIN IMMEDIATE")
            head = db.execute(
                "SELECT generation,digest,owner,state,ticket FROM grants WHERE job=?",
                (job,),
            ).fetchone()
            if not head or head[:2] != (generation, digest) or head[4] != ticket:
                return "stale"
            if head[3] != "open":
                return head[3]
            if self.mode == "live":
                pk = Ed25519PublicKey.from_public_bytes(head[2])
                if verify(pk, DOMAIN, proof) != challenge:
                    return "unproven"
            db.execute(
                "INSERT INTO effects VALUES(?,?,?,?)",
                (job, generation, image, token_hex(24)),
            )
            if interrupt:
                # Deliberately close the connection with the effect still provisional.
                return "interrupted"
            require(
                db.execute(
                    "UPDATE grants SET state='spent' WHERE job=? AND state='open'",
                    (job,),
                ).rowcount
                == 1
            )
            db.commit()
            return "posted"


def inspect(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)])
        rows = db.execute("""SELECT g.job,g.generation,g.state,g.digest,e.generation,e.content,e.receipt
        FROM grants g LEFT JOIN effects e ON g.job=e.job""").fetchall()
        effects = db.execute("SELECT count(*) FROM effects").fetchone()[0]
        require(effects == sum(row[2] == "spent" for row in rows))
        result = {}
        for job, gen, state, digest, version, content, receipt in rows:
            if state == "spent":
                require(
                    gen == version and sha256(content).hexdigest() == digest and receipt
                )
            else:
                require(
                    state in ("open", "cancelled")
                    and version is content is receipt is None
                )
            result[job] = (gen, state, receipt)
        return result
