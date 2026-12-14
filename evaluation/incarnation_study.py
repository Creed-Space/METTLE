"""Synthetic fault injection. Each fixture owns isolated voter and registry rows."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
from itertools import permutations
from pathlib import Path
import sqlite3
import sys
from threading import Barrier

from evaluation.admission_study import evidence
from evaluation.evidence import require
from evaluation.failover import connect as voter
from evaluation.failover_study import initialise, loss_control
from evaluation.incarnation import (
    REGISTRY,
    OUTBOX,
    gate,
    register,
    withdraw,
    ballot,
    retire,
    admit,
    log,
)

KINDS = (
    "withdrawn",
    "valid",
    "rollback",
    "double",
    "double_valid",
    "pending",
    "pending_double",
    "stale_epoch",
    "second_generation",
    "concurrent_admit",
    "correlated_loss",
)


def setup(p):
    initialise(p)
    for name, schema in (("registry", REGISTRY), ("outbox", OUTBOX)):
        with closing(sqlite3.connect(p / (name + ".sqlite"))) as db:
            db.executescript(schema)


def cases():
    for kind in KINDS:
        for order in permutations("ABC"):
            for mode in ("direct", "choice"):
                roles = "".join(order)
                yield evidence(kind + roles, mode)[0], kind, roles, mode


def stage(p, k, kind, roles, pool):
    a, b, c = roles
    register(p, k)
    with gate(p) as db:
        original = db.execute(
            "SELECT seal FROM slots WHERE k=? AND node=?", (k, a)
        ).fetchone()[0]
    pair = [(a, 1), (b, 1)]
    if kind in ("valid", "double_valid", "second_generation", "concurrent_admit"):
        initial = ballot(p, k, pair, 1, "use:first")
    else:
        withdraw(p, k)
        initial = ballot(
            p, k, pair, 1, "withdraw", a if kind.startswith("pending") else None
        )
    if kind in ("rollback", "correlated_loss"):
        # Simulate the actual initial empty snapshot for this key only.
        with closing(voter(p, a)) as db, db:
            db.execute("DELETE FROM voter WHERE k=?", (k,))
        if kind == "correlated_loss":
            with gate(p) as db:
                db.execute(
                    "UPDATE slots SET seal=? WHERE k=? AND node=?", (original, k, a)
                )
                log(db, k, "rolled_back_witness", a)
        probe = ballot(p, k, [(a, 1), (c, 1)], 2, "use:probe")
        return initial[0], probe[0]
    if kind in ("double", "double_valid", "pending_double"):
        barrier = Barrier(2, timeout=20)

        def replace(n):
            barrier.wait()
            with gate(p) as db:
                return retire(db, k, n, 1)

        require(list(pool.map(replace, [a, b])) == [2, 2])
    else:
        with gate(p) as db:
            require(retire(db, k, a, 1) == 2)
    require(admit(p, k, (a, 2), [(c, 1), (c, 1), (a, 2)], 2) == "quarantine")
    probe = ballot(p, k, [(a, 2), (c, 1)], 2, "use:probe")
    return initial[0], probe[0]


def recover(p, k, kind, roles, pool):
    a, b, c = roles
    sponsors = [(b, 1), (c, 1)]
    candidate = (a, 2)
    if kind == "correlated_loss":
        return ("unsafe_control",)
    old = ballot(p, k, [(a, 1), (c, 1)], 3, "use:old")[0]
    if kind == "stale_epoch":
        require(admit(p, k, candidate, sponsors, 1) == "quarantine")
    if kind == "concurrent_admit":
        barrier = Barrier(2, timeout=20)

        def promote(epoch):
            barrier.wait()
            return admit(p, k, candidate, sponsors, epoch)

        require(sorted(pool.map(promote, [4, 5])) == ["admitted", "invalid"])
        status = "admitted"
    else:
        status = admit(p, k, candidate, sponsors, 4)
    if kind == "second_generation":
        with gate(p) as db:
            require(retire(db, k, a, 2) == 3)
        require(admit(p, k, candidate, sponsors, 5) == "invalid")
        candidate = (a, 3)
        require(admit(p, k, candidate, sponsors, 6) == "admitted")
        require(ballot(p, k, [(a, 2), (c, 1)], 7, "use:old")[0] == "held")
    if kind in ("double", "double_valid", "pending_double"):
        require(admit(p, k, (b, 2), [(a, 2), (c, 1)], 5) == "quarantine")
    stale = ballot(p, k, [(a, 1), (c, 1)], 8, "use:resurrect")[0]
    pair = [candidate, (c, 1)]
    if kind.startswith("pending"):
        require(ballot(p, k, pair, 9, "use:before_retry")[0] == "pending")
        ballot(p, k, pair, 10, "withdraw")
    result = ballot(p, k, pair, 11, "use:after")
    return old, status, stale, result[0]


def run(folder, phase):
    if phase == "stage":
        setup(folder)
    with (
        (folder / (phase + ".csv")).open("x", newline="") as f,
        ThreadPoolExecutor(2) as pool,
    ):
        out = csv.writer(f)
        out.writerow(["key", "kind", "roles", "mode", "results"])
        for k, kind, roles, mode in cases():
            result = (stage if phase == "stage" else recover)(
                folder, k, kind, roles, pool
            )
            out.writerow([k, kind, roles, mode, " ".join(result)])
    loss_control(folder, phase)


if __name__ == "__main__":
    require(sys.argv[1] in ("stage", "recover"))
    run(Path(sys.argv[2]), sys.argv[1])
