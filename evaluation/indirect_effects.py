"""Synthetic queued effects. SQLite connection authority is local to each worker."""

from contextlib import closing, contextmanager
import sqlite3

from evaluation.archive_floor import connect

POLICIES = ("producer", "first", "every", "pinned", "bound")
WRITES = (sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE)
SCHEMA = """
CREATE TABLE pins(op,edge,zone,owner,PRIMARY KEY(op,edge));
CREATE TABLE routes(op,edge,zone,owner,PRIMARY KEY(op,edge));
CREATE TABLE grants(op,edge,zone,owner,active,PRIMARY KEY(op,edge));
CREATE TABLE jobs(op PRIMARY KEY);
CREATE TABLE drafts(op PRIMARY KEY);
CREATE TABLE outbox(op,edge,PRIMARY KEY(op,edge));
CREATE TABLE receipts(op,edge,zone,owner,PRIMARY KEY(op,edge));
CREATE TABLE legacy(id PRIMARY KEY, uses, withdrawn, claim, writer, edge);
CREATE TABLE fresh(id PRIMARY KEY, uses, writer, edge);
CREATE TABLE mutations(seq INTEGER PRIMARY KEY, op, edge, zone, owner);
CREATE TRIGGER record_old AFTER UPDATE OF uses ON legacy BEGIN
    INSERT INTO mutations(op,edge,zone,owner) VALUES(NEW.writer,NEW.edge,'legacy',NEW.id);
END;
CREATE TRIGGER record_new AFTER UPDATE OF uses ON fresh BEGIN
    INSERT INTO mutations(op,edge,zone,owner) VALUES(NEW.writer,NEW.edge,'fresh',NEW.id);
END;
CREATE TRIGGER emit_job AFTER INSERT ON drafts BEGIN
    INSERT INTO outbox VALUES(NEW.op,'primary');
END;
"""
INLINE = """CREATE TRIGGER inline_copy AFTER UPDATE OF uses ON fresh BEGIN
    UPDATE legacy SET uses=uses+1,writer=NEW.writer,edge='mirror' WHERE id=NEW.writer;
END"""
MIRROR = """CREATE TRIGGER enqueue_copy AFTER UPDATE OF uses ON fresh
    WHEN NEW.edge='primary' BEGIN
    INSERT INTO outbox VALUES(NEW.writer,'mirror');
END"""


@contextmanager
def worker(path, policy, role):
    if policy not in POLICIES or role not in ("producer", "first", "consumer", "retry"):
        raise ValueError("unknown policy or worker")
    limited = (
        role == "producer"
        or policy in ("every", "pinned", "bound")
        or (policy == "first" and role == "first")
    )

    def authorize(action, table, column, schema, trigger):
        if action in WRITES and (
            table in ("grants", "pins", "routes") or (limited and table == "legacy")
        ):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    with closing(connect(path)) as db:
        db.set_authorizer(authorize)
        yield db


def enqueue(path, policy, claims):
    with worker(path, policy, "producer") as db, db:
        db.executemany("INSERT INTO jobs VALUES(?)", [(op,) for op in claims])


def forward(path, policy, *, delegated):
    with worker(path, policy, "first") as db, db:
        if delegated:
            db.execute("INSERT INTO outbox SELECT op,'primary' FROM jobs")
        else:
            db.execute("INSERT INTO drafts SELECT op FROM jobs")


def _apply(db, policy, op, edge, *, cut=False):
    """One edge, one effect receipt. A denied or interrupted transaction has neither."""
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute(
                "SELECT 1 FROM receipts WHERE op=? AND edge=?", (op, edge)
            ).fetchone():
                return "retry"
            route = "pins" if policy in ("pinned", "bound") else "routes"
            dest = db.execute(
                f"SELECT zone,owner FROM {route} WHERE op=? AND edge=?", (op, edge)
            ).fetchone()
            if not dest or dest[0] not in ("fresh", "legacy"):
                return "unknown"
            if policy == "bound":
                if not db.execute("SELECT 1 FROM jobs WHERE op=?", (op,)).fetchone():
                    return "orphan"
                allowed = db.execute(
                    "SELECT zone,owner FROM grants WHERE op=? AND edge=? AND active=1",
                    (op, edge),
                ).fetchone()
                if dest != allowed:
                    return "unapproved"
            zone, owner = dest
            changed = db.execute(
                f"UPDATE {zone} SET uses=uses+1,writer=?,edge=? WHERE id=?",
                (op, edge, owner),
            )
            if changed.rowcount != 1:
                db.rollback()
                return "unresolved"
            db.execute("INSERT INTO receipts VALUES(?,?,?,?)", (op, edge, zone, owner))
            if cut:
                db.rollback()
                return "interrupted"
    except sqlite3.DatabaseError as exc:
        if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_AUTH:
            return "denied"
        raise
    return "applied"


def consume(path, policy, role, *, cut=False):
    if role == "producer":
        raise ValueError("a producer does not drain the queue")
    with worker(path, policy, role) as db:
        query = (
            "SELECT op,'primary' FROM jobs"
            if role == "first"
            else "SELECT op,edge FROM outbox"
        )
        jobs = db.execute(query + " ORDER BY op").fetchall()
        return [(op, edge, _apply(db, policy, op, edge, cut=cut)) for op, edge in jobs]
