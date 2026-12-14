"""Single-successor experiment with a mandatory local execution authority."""

from contextlib import closing
import sqlite3

from evaluation.archive_floor import connect, lookup
from evaluation.delivery_receipt import readonly
from evaluation.epoch_witness import tip
from evaluation.freshness import mark
from evaluation.retained_finalisation import KEY


def init(root, claims):
    """Fixture only: before any attempt is allowed to execute."""
    with closing(sqlite3.connect(root / "authority.sqlite")) as c, c:
        c.executescript("""
        CREATE TABLE permits(k,slot,inc,n,head,epoch,ticket,action,attempt,state,
            PRIMARY KEY(k,slot,inc,n));
        CREATE TABLE fences(k,slot,inc,n,head,epoch,ticket,action,attempt,
            PRIMARY KEY(k,slot,inc,n));
        """)
        c.executemany("INSERT INTO permits VALUES(?,?,?,?,?,?,?,?,0,'open')", claims)
    with closing(sqlite3.connect(root / "outcomes.sqlite")) as c:
        c.execute(
            "CREATE TABLE outcomes(k,slot,inc,n,head,epoch,ticket,action,attempt,PRIMARY KEY(k,slot,inc,n))"
        )


def binding(case, slot, inc, entries, epoch, ticket, action):
    _, n, h = mark(case, slot, inc, entries)
    if not n or action not in ("final", "cancelled"):
        raise ValueError("invalid claim")
    return case[0], slot, inc, n, h, epoch, ticket, action


def transition(root, p, floor, args, op, attempt=0, *, cut=None, outcomes=None):
    claim = binding(*args)
    key = claim[:4]
    case, slot, inc, entries, epoch, ticket, action = args
    files = {
        "evidence": outcomes or root / "outcomes.sqlite",
        "cp": p / "checkpoint.sqlite",
    }
    if op == "execute":
        files.update(
            wit=p / "witness.sqlite", gr=p / "archive.sqlite", rx=p / "receiver.sqlite"
        )
    try:
        with closing(connect(root / "authority.sqlite")) as c, c:
            for name, path in files.items():
                c.execute(
                    f"ATTACH DATABASE ? AS {name}",
                    (path.resolve().as_uri() + "?mode=rw",),
                )
            for name in ("main", *files):
                if (
                    c.execute(f"PRAGMA {name}.journal_mode").fetchone()[0] != "delete"
                    or c.execute(f"PRAGMA {name}.synchronous").fetchone()[0] < 2
                ):
                    raise ValueError("requires full synchronous rollback journals")
            c.execute("BEGIN IMMEDIATE")

            def get(table):
                return c.execute(f"SELECT * FROM {table} WHERE " + KEY, key).fetchone()

            permit = get("permits")
            checkpoint = get("cp.checkpoints")
            outcome = get("evidence.outcomes")
            proof = get("fences")
            if (
                not permit
                or not checkpoint
                or permit[:8] != claim
                or checkpoint[:8] != claim
            ):
                return "unverified"
            generation, state = permit[-2:]
            if generation not in (0, 1) or proof != (
                (*claim, 0) if generation or state == "fenced" else None
            ):
                return "inconsistent"
            if state == "done":
                if outcome != (*claim, generation):
                    return "inconsistent"
                if op == "execute":
                    return "duplicate" if generation == attempt else "revoked"
                c.execute("UPDATE cp.checkpoints SET confirmed=1 WHERE " + KEY, key)
                return "confirmed"
            if outcome or checkpoint[-1]:
                return "inconsistent"
            if op == "fence":
                if state == "open" and generation == 0:
                    c.execute("UPDATE permits SET state='fenced' WHERE " + KEY, key)
                    if cut == "fence":
                        c.rollback()
                        return "interrupted"
                    c.execute("INSERT INTO fences VALUES(?,?,?,?,?,?,?,?,0)", claim)
                    return "proved"
                return "proved" if state == "fenced" else "assigned"
            if op == "assign":
                if state == "fenced" and generation == 0 and proof == (*claim, 0):
                    c.execute(
                        "UPDATE permits SET attempt=1,state='open' WHERE " + KEY, key
                    )
                    return "assigned"
                return "assigned" if generation == 1 and state == "open" else "no_proof"
            if op != "execute":
                raise ValueError(op)
            if state != "open" or generation != attempt:
                return "revoked"
            if get("wit.decisions") or get("rx.effects") or get("gr.deliveries"):
                return "inconsistent"
            grant = c.execute(
                "SELECT * FROM gr.grants WHERE " + KEY + " AND epoch=?", (*key, epoch)
            ).fetchone()
            issued = c.execute(
                "SELECT * FROM wit.issued WHERE " + KEY + " AND epoch=?", (*key, epoch)
            ).fetchone()
            active = c.execute(
                "SELECT epoch,phase FROM gr.epochs WHERE k=? AND slot=? AND inc=?",
                key[:3],
            ).fetchone()
            if (
                issued != claim[:7]
                or grant != (*claim[:7], "prepared")
                or active != (epoch, "active")
                or tip(c, key[:3]) != epoch
            ):
                return "stale"
            with closing(readonly(floor)) as f:
                if action == "final":
                    if lookup(f, case, slot, inc) != claim[3:5]:
                        return "stale"
                    c.execute("INSERT INTO rx.effects VALUES(?,?,?,?,?)", claim[:5])
                    c.execute("INSERT INTO gr.deliveries VALUES(?,?,?,?,?)", claim[:5])
                c.execute("INSERT INTO wit.decisions VALUES(?,?,?,?,?,?,?,?)", claim)
                c.execute(
                    "UPDATE gr.grants SET state=? WHERE " + KEY + " AND epoch=?",
                    (action, *key, epoch),
                )
                if cut == "effect":
                    c.rollback()
                    return "interrupted"
                c.execute(
                    "INSERT INTO evidence.outcomes VALUES(?,?,?,?,?,?,?,?,?)",
                    (*claim, attempt),
                )
                c.execute("UPDATE permits SET state='done' WHERE " + KEY, key)
                c.commit()
            return "executed"
    except sqlite3.OperationalError as exc:
        if exc.sqlite_errorcode == sqlite3.SQLITE_CANTOPEN:
            return "unavailable"
        raise


def resolve(root, p, floor, args):
    """The fence must commit and be read back before a replacement can run."""

    def step(op):
        return transition(root, p, floor, args, op, 1)

    result = step("fence")
    if result not in ("proved", "assigned"):
        return result
    result = step("assign")
    if result != "assigned":
        return result
    result = step("execute")
    if result not in ("executed", "duplicate"):
        return result
    return step("fence")
