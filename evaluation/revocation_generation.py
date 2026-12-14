"""Mandatory dual generation gate for the bounded single-successor experiment."""

from contextlib import closing
import sqlite3

from evaluation.archive_floor import connect, lookup
from evaluation.delivery_receipt import readonly
from evaluation.epoch_witness import tip
from evaluation.retained_finalisation import KEY
from evaluation.uncertain_claim import binding


def enrol(root):
    """Fixture-only initialisation before attempts are released."""
    with closing(readonly(root / "authority.sqlite")) as c:
        claims = c.execute("SELECT * FROM permits").fetchall()
    if any(row[-2:] != (0, "open") for row in claims):
        raise ValueError("requires initial permits")
    with closing(connect(root / "outcomes.sqlite")) as c, c:
        c.execute(
            "CREATE TABLE generations(k,slot,inc,n,head,epoch,ticket,action,g INTEGER NOT NULL,PRIMARY KEY(k,slot,inc,n))"
        )
        c.executemany(
            "INSERT INTO generations VALUES(?,?,?,?,?,?,?,?,0)",
            [row[:8] for row in claims],
        )


def transition(root, p, floor, args, op, attempt=0, *, evidence=None, cut=None):
    claim = binding(*args)
    key = claim[:4]
    case, slot, inc, entries, epoch, ticket, action = args
    files = {"ev": evidence or root / "outcomes.sqlite", "cp": p / "checkpoint.sqlite"}
    if op == "execute":
        files.update(
            wit=p / "witness.sqlite", gr=p / "archive.sqlite", rx=p / "receiver.sqlite"
        )
    try:
        with closing(connect(root / "authority.sqlite")) as c, c:
            for alias, path in files.items():
                c.execute(
                    f"ATTACH DATABASE ? AS {alias}",
                    (path.resolve().as_uri() + "?mode=rw",),
                )
            for name in ("main", *files):
                if (
                    c.execute(f"PRAGMA {name}.journal_mode").fetchone()[0] != "delete"
                    or c.execute(f"PRAGMA {name}.synchronous").fetchone()[0] < 2
                ):
                    raise ValueError("full synchronous rollback journal required")
            c.execute("BEGIN IMMEDIATE")

            def get(table):
                return c.execute(f"SELECT * FROM {table} WHERE " + KEY, key).fetchone()

            permit, retained, cp = (
                get("permits"),
                get("ev.generations"),
                get("cp.checkpoints"),
            )
            proof, outcome = get("fences"), get("ev.outcomes")
            if not all(r and r[:8] == claim for r in (permit, retained, cp)):
                return "unverified"
            generation, state = permit[-2:]
            if generation not in (0, 1) or state not in ("open", "done", "fenced"):
                return "inconsistent"
            if proof != ((*claim, 0) if generation else None) or (
                state == "fenced" and generation != 1
            ):
                return "inconsistent"
            if state == "done":
                if retained[-1] != generation or outcome != (*claim, generation):
                    return "inconsistent"
                if op == "execute":
                    return "duplicate" if attempt == generation else "revoked"
                c.execute("UPDATE cp.checkpoints SET confirmed=1 WHERE " + KEY, key)
                return "confirmed"
            if outcome or cp[-1]:
                return "inconsistent"
            if op == "fence" and generation == 0 and state == "open":
                if retained[-1] == 0:
                    c.execute("UPDATE ev.generations SET g=1 WHERE " + KEY, key)
                    if cut == "before_commit":
                        c.rollback()
                        return "interrupted"
                    return "published"
                if retained[-1] == 1:
                    # Only this forward repair may close a mismatch. It cannot assign.
                    c.execute(
                        "UPDATE permits SET attempt=1,state='fenced' WHERE " + KEY, key
                    )
                    c.execute("INSERT INTO fences VALUES(?,?,?,?,?,?,?,?,0)", claim)
                    return "proved"
                return "inconsistent"
            if generation != retained[-1]:
                return "mismatch"
            if op == "fence":
                return "proved" if state == "fenced" else "assigned"
            if op == "assign":
                if generation != 1:
                    return "no_proof"
                if state == "fenced":
                    c.execute("UPDATE permits SET state='open' WHERE " + KEY, key)
                return "assigned"
            if op != "execute":
                raise ValueError(op)
            if state != "open" or attempt != generation:
                return "revoked"
            if get("wit.decisions") or get("gr.deliveries") or get("rx.effects"):
                return "inconsistent"

            def scoped(table):
                return c.execute(
                    f"SELECT * FROM {table} WHERE " + KEY + " AND epoch=?",
                    (*key, epoch),
                ).fetchone()

            active = c.execute(
                "SELECT epoch,phase FROM gr.epochs WHERE k=? AND slot=? AND inc=?",
                key[:3],
            ).fetchone()
            if (
                scoped("wit.issued") != claim[:7]
                or scoped("gr.grants") != (*claim[:7], "prepared")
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
                c.execute(
                    "INSERT INTO ev.outcomes VALUES(?,?,?,?,?,?,?,?,?)",
                    (*claim, generation),
                )
                c.execute("UPDATE permits SET state='done' WHERE " + KEY, key)
                if cut == "effect":
                    c.rollback()
                    return "interrupted"
                c.commit()
            return "executed"
    except sqlite3.OperationalError as exc:
        if exc.sqlite_errorcode == sqlite3.SQLITE_CANTOPEN:
            return "unavailable"
        raise


def resolve(root, p, floor, args):
    def step(op):
        return transition(root, p, floor, args, op, 1)

    status = step("fence")
    if status == "published":
        status = step("fence")
    if status not in ("proved", "assigned"):
        return status
    status = step("assign")
    if status != "assigned":
        return status
    status = step("execute")
    return step("fence") if status in ("executed", "duplicate") else status
