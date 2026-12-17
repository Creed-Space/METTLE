"""Collect controlled SQLite receiver commits outside the writer's process and files."""

from concurrent.futures import ProcessPoolExecutor, wait
from contextlib import closing
from hashlib import sha256
from itertools import product
import json
import multiprocessing
import os
from pathlib import Path
from secrets import token_hex
import sqlite3
import sys
from tempfile import TemporaryDirectory
from typing import NamedTuple

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from evaluation import commit_recovery as rec, commit_recovery_study as prior
from evaluation import write_history as history
from evaluation.evidence import require

PAIRS = (
    ("reindex", "vacuum"),
    ("vacuum", "reindex"),
    ("vacuum", "refresh"),
    ("vacuum", "rewind"),
)
PHYSICAL = (("refresh", "rewind"), ("pre_spend", "rewind"))


class Mounted(NamedTuple):
    home: Path
    bank: Path

    def __truediv__(self, file):
        return self.bank if file == "receiver.sqlite" else self.home / "original" / file


def backup(src, dst):
    with closing(rec.reader(src)) as source, closing(sqlite3.connect(dst)) as target:
        source.backup(target)


def instrument(src, p):
    """The local feed shares the transaction with the receiver; it has no commit IDs."""
    backup(src, p)
    with closing(sqlite3.connect(p, isolation_level=None)) as db:
        db.execute(
            "CREATE TABLE feed(seq INTEGER PRIMARY KEY, tab, op, prior, following)"
        )
        for tab in ("effects", "events"):
            fields = [r[1] for r in db.execute(f"PRAGMA table_info({tab})")]
            for op in ("UPDATE", "INSERT", "DELETE"):
                old = "json_array(" + ",".join(f"OLD.{x}" for x in fields) + ")"
                new = "json_array(" + ",".join(f"NEW.{x}" for x in fields) + ")"
                if op == "INSERT":
                    old = "NULL"
                if op == "DELETE":
                    new = "NULL"
                db.execute(f"""CREATE TRIGGER record_{tab}_{op} AFTER {op} ON {tab}
                    BEGIN INSERT INTO feed(tab,op,prior,following)
                    VALUES('{tab}','{op}',{old},{new}); END""")
        require(db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",))


def feed(db):
    return [
        [tab, op, json.loads(a) if a else None, json.loads(b) if b else None]
        for tab, op, a, b in db.execute(
            "SELECT tab,op,prior,following FROM feed ORDER BY seq"
        )
    ]


def setup(db):
    db.execute("PRAGMA wal_autocheckpoint=0")
    db.execute("PRAGMA cache_spill=OFF")
    db.execute("PRAGMA synchronous=FULL")
    require(db.execute("PRAGMA journal_mode").fetchone() == ("wal",))


def write(p, edge, changes):
    """Worker's own proposed account from direct before/after reads. Never reads feed."""
    claimed = []
    with closing(sqlite3.connect(p, isolation_level=None)) as db:
        setup(db)

        def apply(tab, clause, args=()):
            def read():
                return list(
                    db.execute(f"SELECT * FROM {tab} WHERE edge=?", (edge,)).fetchone()
                )

            old = read()
            require(
                db.execute(
                    f"UPDATE {tab} SET {clause} WHERE edge=?", (*args, edge)
                ).rowcount
                == 1
            )
            return [tab, "UPDATE", old, read()]

        db.execute("BEGIN")
        cancelled = apply("effects", "uses=uses")
        db.execute("ROLLBACK")
        db.execute("BEGIN IMMEDIATE")
        db.execute("SAVEPOINT transient")
        apply("effects", "uses=uses")
        db.execute("ROLLBACK TO transient")
        db.execute("RELEASE transient")
        for value in changes:
            claimed.append(apply("effects", "uses=?,attempt=?", value))
            claimed.append(apply("events", "active=active"))
        db.execute("COMMIT")
    return os.getpid(), claimed, cancelled


def service(db, op, home, tmp):
    """A serial participant performs only the named local operation on its own handle."""
    if op == "reindex":
        db.execute("REINDEX main.effects")
    elif op == "vacuum":
        db.execute("VACUUM")
    else:
        if op == "refresh":
            source = tmp / "current.sqlite"
            with closing(sqlite3.connect(source)) as target:
                db.backup(target)
        else:
            source = (
                home / {"pre_spend": "unspent.sqlite", "rewind": "initial.sqlite"}[op]
            )
        with closing(rec.reader(source)) as src:
            src.backup(db)


def schedules(n):
    plans = [
        ("writes", order, first, pair)
        for order, first, pair in product((0, 1), (1, 2, 3), PAIRS)
    ]
    plans.extend(("maintenance", 0, 0, p) for p in PAIRS)
    plans.extend(("physical", 0, 0, p) for p in PHYSICAL)
    return plans[n % len(plans) :] + plans[: n % len(plans)]


def episode(out, home, row, alt, schedule, pool, signer, files):
    arm, order, first, pair = schedule
    d = rec.original(row)
    run = token_hex(16)
    base = sha256((home / "initial.sqlite").read_bytes()).hexdigest()
    reports, rolled = [], []
    old_log, old_rows = b"", []
    with TemporaryDirectory(dir=out) as work:
        tmp = Path(work)
        p = tmp / "receiver.sqlite"
        backup(home / "template.sqlite", p)
        require(sha256(p.read_bytes()).hexdigest() == base)
        view = Mounted(home, p)
        with (
            closing(sqlite3.connect(p, isolation_level=None)) as db,
            (out / "logs" / (run + ".wal")).open("xb") as journal,
        ):
            setup(db)
            require(not feed(db))
            opening = rec.observe(view, row)
            require(rec.state(row, opening) == "continuous")

            def retain(operation=None):
                nonlocal old_log, old_rows
                wal = Path(str(p) + "-wal").read_bytes()
                ends = history.boundaries(wal)
                require(
                    wal.startswith(old_log)
                    and (ends[-2] if len(ends) > 1 else 0) == len(old_log)
                )
                key = history.window(run, d.attempt, base, old_log, wal, len(ends))
                now = feed(db)
                prefix = now[: len(old_rows)] == old_rows
                delta = now[len(old_rows) :] if prefix else []
                journal.write(wal[len(old_log) :])
                journal.flush()
                os.fsync(journal.fileno())
                prior.record(
                    files["states"], dict(key=key, facts=rec.observe(view, row))
                )
                prior.record(
                    files["groups"],
                    dict(key=key, rows=delta, reset=not prefix, local=len(now)),
                )
                if operation:
                    prior.record(
                        files["receipts"], history.attest(signer, key, operation)
                    )
                old_rows, old_log = now, wal

            if arm == "writes":
                a, b = [(0, None), (1, alt)][:: (-1 if order else 1)]
                same = (1, d.attempt)
                sequence = [a, same, b, same]
                for changes in (sequence[:first], sequence[first:]):
                    task = pool.submit(write, p, d.action.edge, changes)
                    wait([task])
                    if task.exception():
                        task.result()
                    # The participant seals SQLite's own commit before seeing the worker's claim.
                    retain()
                    pid, account, discarded = task.result()
                    require(pid != os.getpid())
                    reports.append(account)
                    rolled.append(discarded)
            for op in pair:
                service(db, op, home, tmp)
                retain(op)
                reports.append(op)
        final = rec.observe(view, row)
        with closing(rec.reader(p)) as cold:
            local_rows = feed(cold)
        require(local_rows == old_rows)
        prior.record(
            files["trials"],
            dict(
                run=run,
                fixture=home.name,
                arm=arm,
                order=order,
                first=first,
                pair=pair,
                opening=opening,
                final=final,
                report=reports,
                cancelled=rolled,
                local=local_rows,
                base=base,
            ),
        )


def collect(out, limit=40):
    rec.panel.check_version()
    out.mkdir()
    (out / "logs").mkdir()
    signer = Ed25519PrivateKey.generate()
    (out / "participant.pub").write_bytes(signer.public_key().public_bytes_raw())
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        files = {
            k: (out / (k + ".jsonl")).open("x")
            for k in ("states", "groups", "receipts", "trials")
        }
        try:
            for n, (key, i, s) in enumerate(prior.fixtures()):
                if n >= limit:
                    break
                home = out / key
                row = rec.fixture(home, i, s)
                with (home / "anchor.json").open("x") as f:
                    prior.record(f, row)
                instrument(
                    home / "original" / "receiver.sqlite", home / "template.sqlite"
                )
                instrument(
                    home / "prepared" / "receiver.sqlite", home / "unspent.sqlite"
                )
                backup(home / "template.sqlite", home / "initial.sqlite")
                alt = rec.observe(rec.View(home, "replacement"), row)["receiver"][-1]
                for schedule in schedules(n):
                    episode(out, home, row, alt, schedule, pool, signer, files)
                print(key, "complete", flush=True)
        finally:
            for stream in files.values():
                stream.close()


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
