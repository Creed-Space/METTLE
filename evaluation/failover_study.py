"""Three SQLite voters. Run stage and recover in separate Python processes."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
from itertools import permutations
import json
from pathlib import Path
import sqlite3
import sys
from threading import Barrier

from evaluation.admission_study import evidence
from evaluation.failover import SCHEMA, NODES, prepare, accept, propose
from evaluation.evidence import require

KINDS = (
    "stale",
    "split",
    "delayed",
    "isolated",
    "majority",
    "lost_reply",
    "competing",
    "restart",
    "minority_veto_seen",
    "minority_veto_missed",
    "partial_use_seen",
    "partial_use_missed",
)


def initialise(path):
    path.mkdir(exist_ok=True)
    for node in NODES:
        with closing(sqlite3.connect(path / (node + ".sqlite"))) as db:
            db.executescript(SCHEMA)


def cases():
    for mode in ("direct", "choice"):
        for roles in permutations(NODES):
            for kind in KINDS:
                key = evidence(kind + "".join(roles), mode)[0]
                for q in (1, 2):
                    yield key + str(q), mode, kind, "".join(roles), q


def stage(p, k, kind, roles, q, pool):
    a, b, c = roles
    left = a + b if q == 2 else a
    right = c + b if q == 2 else c

    def send(nodes, n, op, deliver=None):
        return propose(p, k, nodes, n, op, q, deliver)

    if kind == "stale":
        return [send(a + b, 1, "withdraw"), send(right, 2, "use:late")]
    if kind == "split":
        return [send(b + c, 1, "withdraw"), send(a, 2, "use:late")]
    if kind == "delayed":
        require(prepare(p, k, left, 1, q) == ())
        stop = send(right, 2, "withdraw")
        ok = accept(p, k, left, 1, ("use:late",), q)
        return [stop, ("ack", ("use:late",)) if ok else ("fenced", None)]
    if kind == "isolated":
        return [send(a, 1, "use:valid")]
    if kind == "majority":
        return [send(right, 1, "use:valid")]
    if kind == "lost_reply":
        require(send(a + b, 1, "use:retry")[0] == "ack")
        return [("lost", None)]
    if kind == "competing":
        barrier = Barrier(2, timeout=20)

        def attempt(args):
            barrier.wait()
            return send(*args)

        return list(pool.map(attempt, [(left, 1, "use:race"), (right, 2, "withdraw")]))
    if kind == "restart":
        return [send(a + b, 1, "withdraw")]
    op = "withdraw" if kind.startswith("minority") else "use:pending"
    return [send(a + b, 1, op, a)]


def recover(p, k, kind, roles, q):
    a, b, c = roles
    nodes = c + (a if kind.endswith("_seen") else b) if q == 2 else c
    op = {
        "lost_reply": "use:retry",
        "isolated": "use:valid",
        "restart": "use:late",
    }.get(kind, "sync")
    if kind.startswith("minority"):
        op = "use:probe"
    result = propose(p, k, nodes, 3, op, q)
    # Only the protected arm has a defined catch-up rule. Retain divergent controls.
    return [result, propose(p, k, NODES, 4, "sync", q)] if q == 2 else [result]


def loss_control(p, phase):
    # Preserve failed replicas intact. New, empty replacements reuse their identities.
    for lost in ("A", "AB"):
        path = p / ("loss_" + lost)
        if phase == "stage":
            initialise(path)
            require(propose(path, "control", "AB", 1, "withdraw")[0] == "ack")
        else:
            for node in lost:
                file = path / (node + ".sqlite")
                file.rename(path / (node + ".retired.sqlite"))
                with closing(sqlite3.connect(file)) as db:
                    db.executescript(SCHEMA)
            print("lost", lost, propose(path, "control", "AC", 2, "use:late"))


def run(p, phase):
    if phase == "stage":
        initialise(p)
    with (
        (p / (phase + ".csv")).open("x", newline="") as f,
        ThreadPoolExecutor(2) as pool,
    ):
        out = csv.writer(f)
        out.writerow(["key", "mode", "kind", "roles", "quorum", "results"])
        for k, mode, kind, roles, q in cases():
            results = (
                stage(p, k, kind, roles, q, pool)
                if phase == "stage"
                else recover(p, k, kind, roles, q)
            )
            out.writerow([k, mode, kind, roles, q, json.dumps(results)])
    loss_control(p, phase)


if __name__ == "__main__":
    require(sys.argv[1] in ("stage", "recover"))
    run(Path(sys.argv[2]), sys.argv[1])
