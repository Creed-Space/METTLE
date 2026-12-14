"""Pair strict and single-survivor recovery on identical initial stores."""

import csv
from pathlib import Path
import sys
from evaluation import single_survivor as r
from evaluation.evidence import require
from evaluation.epoch_witness import locked
from evaluation.receiver_freshness_study import inputs
from evaluation.sender_intent_study import stage

PRIOR = Path("output/suite13-intent-reconstruction-20261214/results.csv")
ORDERS = ("sender_online", "sender_receiver")
MODES = (
    "paired",
    "cut",
    "after_repair",
    "fork",
    "newer_peer",
    "missing",
    "old_digest",
    "superseded",
    "correlated",
)


def setup(p, order, mode, rows):
    require(stage(p, order, rows) == "confirmed")
    latest = [
        (*b[:8], 2) if mode in ("superseded", "correlated") else b for a, b in rows
    ]
    r.gate.witness(p, latest)
    if mode in ("old_digest", "correlated"):
        r.gate.witness(p / "old", [a if mode == "old_digest" else b for a, b in rows])
        (p / "digest.sqlite").rename(p / "advanced_digest.sqlite")
        (p / "old/digest.sqlite").rename(p / "digest.sqlite")
    if mode == "missing":
        (p / "digest.sqlite").rename(p / "offline.sqlite")
    if mode in ("fork", "newer_peer"):
        file, table = (
            ("online", "authority")
            if order == "sender_online"
            else ("minimum", "minimum")
        )
        with locked(p / (file + ".sqlite")) as c:
            for a, b in rows:
                other = (
                    (*b[:6], "other-ticket", *b[7:]) if mode == "fork" else (*b[:8], 2)
                )
                c.execute(
                    f"UPDATE {table} SET binding=? WHERE op=?",
                    (r.encode(other), r.operation_id(a)),
                )


def start(p, mode, a, b):
    op = r.operation_id(a)
    strict = r.gate.restore(p, op)
    require(strict == "disagreement")
    change = r.repair(p, op, cut=mode == "cut")
    before = r.gate.spend(p, b)
    require(before == "held")
    first = "deferred" if mode in ("cut", "after_repair") else r.gate.restore(p, op)
    return strict, change, before, first


def finish(p, mode, a, b):
    op = r.operation_id(a)
    change = r.repair(p, op) if mode == "cut" else "-"
    restore = r.gate.restore(p, op)
    old = r.gate.spend(
        p, a, issuer=p / "old/issuer.sqlite", evidence=p / "old/evidence.sqlite"
    )
    result = r.gate.spend(p, b)
    require(old == "held")
    if result == "accepted":
        require(r.gate.spend(p, b) == "retry")
    else:
        require(result == "held")
    return change, restore, old, result


def run(root, phase):
    data = list(inputs())
    with PRIOR.open() as f:
        prior = [
            (x["mode"], x["action"], x["operation"])
            for x in csv.DictReader(f)
            if x["arm"] == "anchored"
            and x["mode"] in ORDERS
            and x["restoration"] == "disagreement"
        ]
    require(
        len(set(prior)) == 48
        and sorted(prior)
        == sorted((o, k, r.operation_id(a)) for o in ORDERS for k, a, b in data)
    )
    require(phase in ("stage", "recover"))
    staging = phase == "stage"
    fields = (
        "strict repair before first"
        if staging
        else "retry_repair restore original successor"
    )
    with (root / (phase + ".csv")).open("x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("mode order action operation " + fields).split())
        for mode in MODES:
            for order in ORDERS:
                for kind in ("cancel", "final"):
                    rows = [(a, b) for k, a, b in data if k == kind]
                    p = root / f"{mode}_{order}_{kind}"
                    if staging:
                        setup(p, order, mode, rows)
                    for a, b in rows:
                        result = (start if staging else finish)(p, mode, a, b)
                        w.writerow([mode, order, kind, r.operation_id(a), *result])
                    f.flush()
    print(phase, len(data) * len(ORDERS) * len(MODES))


if __name__ == "__main__":
    run(Path(sys.argv[2]), sys.argv[1])
