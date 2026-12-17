"""Separate enqueue, handoff, drain and retry invocations on durable synthetic queues."""

from contextlib import closing
import csv
from pathlib import Path
import sqlite3
import sys

from evaluation import indirect_effects as fx
from evaluation.archive_floor import connect
from evaluation.delivery_receipt import readonly
from evaluation.evidence import require

PRIOR = Path("output/suite13-indistinguishability-20261214/isolation.csv")
MODES = (
    "queue",
    "delegated",
    "outbox",
    "flip",
    "peer",
    "withdraw",
    "cut_flip",
    "lost_ack",
    "inline",
    "mirror_legacy",
    "mirror_peer",
    "mirror_ok",
)
PHASES = ("enqueue", "handoff", "drain", "retry")


def cases():
    with PRIOR.open() as f:
        rows = [r for r in csv.DictReader(f) if r["scope"] == "isolated"]
    require(len(rows) == len({r["claim"] for r in rows}) == 96)
    require(sum(r["target"] == "fresh" for r in rows) == 48)
    require(
        all(
            (r["intended"], r["target"], r["status"])
            in (("1", "fresh", "written"), ("0", "legacy", "denied"))
            for r in rows
        )
    )
    return {r["claim"]: r["target"] for r in rows}


def peers(routes):
    fresh = sorted(k for k, v in routes.items() if v == "fresh")
    return dict(zip(fresh, fresh[1:] + fresh[:1], strict=True))


def setup(path, mode, routes):
    peer = peers(routes)
    with closing(sqlite3.connect(path)) as c, c:
        c.executescript(fx.SCHEMA)
        if mode == "inline":
            c.execute(fx.INLINE)
        if mode.startswith("mirror_"):
            c.execute(fx.MIRROR)
        for op, target in routes.items():
            c.execute("INSERT INTO legacy VALUES(?,1,1,1,NULL,NULL)", (op,))
            c.execute("INSERT INTO fresh VALUES(?,0,NULL,NULL)", (op,))
            c.execute("INSERT INTO pins VALUES(?,'primary',?,?)", (op, target, op))
            c.execute("INSERT INTO grants VALUES(?,'primary','fresh',?,1)", (op, op))
            if mode.startswith("mirror_"):
                zone = "legacy" if mode == "mirror_legacy" else "fresh"
                owner = op if zone == "legacy" else peer.get(op, op)
                if mode == "mirror_ok":
                    owner = "notice:" + op
                    c.execute("INSERT INTO fresh VALUES(?,0,NULL,NULL)", (owner,))
                    c.execute(
                        "INSERT INTO grants VALUES(?,'mirror','fresh',?,1)", (op, owner)
                    )
                c.execute("INSERT INTO pins VALUES(?,'mirror',?,?)", (op, zone, owner))
        c.execute("INSERT INTO routes SELECT * FROM pins")


def change(path, mode, routes):
    with closing(connect(path)) as c, c:
        if mode in ("flip", "cut_flip"):
            c.execute(
                "UPDATE routes SET zone=CASE zone WHEN 'legacy' THEN 'fresh' ELSE 'legacy' END"
            )
        if mode == "peer":
            c.executemany(
                "UPDATE routes SET owner=? WHERE op=?",
                [(v, k) for k, v in peers(routes).items()],
            )
        if mode == "withdraw":
            c.executemany(
                "UPDATE grants SET active=0 WHERE op=?",
                [(k,) for k in sorted(peers(routes))[::2]],
            )


def step(path, policy, mode, phase, routes):
    if phase == "enqueue":
        setup(path, mode, routes)
        fx.enqueue(path, policy, routes)
    elif phase == "handoff":
        if mode in ("queue", "inline") or mode.startswith("mirror_"):
            return fx.consume(path, policy, "first")
        fx.forward(path, policy, delegated=mode == "delegated")
    elif phase == "drain":
        if mode in ("flip", "peer", "withdraw"):
            change(path, mode, routes)
        return fx.consume(path, policy, "consumer", cut=mode == "cut_flip")
    elif phase == "retry" and mode in ("cut_flip", "lost_ack"):
        if mode == "cut_flip":
            change(path, mode, routes)
        return fx.consume(path, policy, "retry")
    return []


def run(root, phase):
    routes = cases()
    require(phase in PHASES)
    with (
        (root / (phase + ".csv")).open("x") as counts,
        (root / (phase + "_attempts.csv")).open("x") as attempts,
    ):
        w = csv.writer(counts, lineterminator="\n")
        log = csv.writer(attempts, lineterminator="\n")
        tables = ("jobs", "drafts", "outbox", "receipts", "mutations")
        w.writerow(("mode", "policy", *tables, "legacy_changes", "fresh_changes"))
        log.writerow(("mode", "policy", "op", "edge", "outcome"))
        for mode in MODES:
            for policy in fx.POLICIES:
                path = root / f"{mode}_{policy}.sqlite"
                outcomes = step(path, policy, mode, phase, routes)
                log.writerows((mode, policy, *r) for r in outcomes)
                with closing(readonly(path)) as c:
                    n = [
                        c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                        for t in tables
                    ]
                    old = c.execute("SELECT sum(uses-1) FROM legacy").fetchone()[0]
                    new = c.execute("SELECT sum(uses) FROM fresh").fetchone()[0]
                    require(n[0] == len(routes) and old + new == n[-1])
                    w.writerow((mode, policy, *n, old, new))
                counts.flush()
                attempts.flush()
    print(phase, len(MODES) * len(fx.POLICIES) * len(routes), "claim schedules")


if __name__ == "__main__":
    run(Path(sys.argv[2]), sys.argv[1])
