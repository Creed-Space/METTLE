"""Local simulation: the ledger owns authoritative uses. Views are hints only."""

from dataclasses import dataclass, astuple
from time import monotonic_ns

LEDGER = """
CREATE TABLE ledger(seq INTEGER PRIMARY KEY, k TEXT,rev INTEGER,token TEXT,
                      op TEXT,request TEXT,at_ns INTEGER);
CREATE UNIQUE INDEX dedupe ON ledger(k,request) WHERE op='use';
CREATE UNIQUE INDEX revisions ON ledger(k,rev) WHERE op!='use';
"""
CACHE = """
CREATE TABLE views(k TEXT PRIMARY KEY, rev INTEGER, token TEXT, state TEXT);
CREATE TABLE local_uses(k TEXT,rev INTEGER,token TEXT,request TEXT,at_ns INTEGER,
                        PRIMARY KEY(k,request));
"""


@dataclass(frozen=True)
class View:
    key: str
    rev: int
    token: str
    state: str


def read(db, key, local=False):
    sql = (
        "SELECT k,rev,token,state FROM views WHERE k=?"
        if local
        else "SELECT k,rev,token,op FROM ledger WHERE k=? AND op!='use' ORDER BY rev DESC LIMIT 1"
    )
    row = db.execute(sql, (key,)).fetchone()
    return View(*row) if row else None


def publish(db, key, token=None):
    """A withdrawal is terminal for this batch, including after restart."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        prior = read(db, key)
        if prior and prior.state == "withdraw":
            return prior
        if token is not None and (not isinstance(token, str) or not token):
            raise ValueError("invalid token")
        view = View(
            key,
            prior.rev + 1 if prior else 1,
            token or "",
            "grant" if token else "withdraw",
        )
        db.execute(
            "INSERT INTO ledger(k,rev,token,op,at_ns) VALUES (?,?,?,?,?)",
            (*astuple(view), monotonic_ns()),
        )
        return view


def refresh(db, view):
    with db:
        db.execute("BEGIN IMMEDIATE")
        previous = read(db, view.key, True)
        if previous and (previous.state == "withdraw" or previous.rev >= view.rev):
            return previous == view
        db.execute("INSERT OR REPLACE INTO views VALUES (?,?,?,?)", astuple(view))
        return True


def valid(db, view):
    return view is not None and view.state == "grant" and read(db, view.key) == view


def use(db, key, view, request):
    """Check the current revision and append the use in one sender transaction."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        if (
            not view
            or view.key != key
            or not valid(db, view)
            or not isinstance(request, str)
            or not request
        ):
            return "held"
        previous = db.execute(
            "SELECT rev,token FROM ledger WHERE k=? AND request=? AND op='use'",
            (view.key, request),
        ).fetchone()
        if previous:
            return "duplicate" if previous == (view.rev, view.token) else "held"
        db.execute(
            "INSERT INTO ledger(k,rev,token,op,request,at_ns) VALUES (?,?,?,'use',?,?)",
            (view.key, view.rev, view.token, request, monotonic_ns()),
        )
        return "used"


def control(db, view, request):
    """Comparator only: a receiver-local effect after cached or split approval."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        if not view or view.state != "grant" or read(db, view.key, True) != view:
            return "held"
        cur = db.execute(
            "INSERT INTO local_uses VALUES (?,?,?,?,?) ON CONFLICT(k,request) DO NOTHING",
            (view.key, view.rev, view.token, request, monotonic_ns()),
        )
        return "used" if cur.rowcount else "duplicate"
