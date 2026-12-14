"""Generate repaired states, then attempt independently confirmed releases after reopen."""

import csv
import json
from pathlib import Path
import sys
from uuid import uuid4

from evaluation import repair_provenance as g
from evaluation.epoch_witness import locked
from evaluation.evidence import require
from evaluation.receiver_freshness_study import inputs
from evaluation.single_survivor_study import ORDERS, setup

PRIOR = Path("output/suite13-single-survivor-20261214/recover.csv")
MODES = (
    "paired",
    "correlated",
    "replay",
    "stale_replay",
    "offline",
    "missing_trace",
    "late_advance",
    "shared_reset",
)
STALE = ("correlated", "stale_replay", "late_advance", "shared_reset")


def stage(p, order, mode, rows):
    setup(p, order, "correlated" if mode in STALE else "paired", rows)
    if mode != "missing_trace":
        g.trace(p)
    path = p / "fresh.sqlite"
    g.enrol(path, [b for a, b in rows])
    results = []
    for a, b in rows:
        op = g.r.operation_id(b)
        require(g.r.repair(p, op) == "repaired")
        require(g.r.gate.restore(p, op) == "restored")
        proof = g.provenance(p, b)
        require(bool(proof) == (mode != "missing_trace"))
        with locked(path) as c:
            reply = g.answer(c, op, proof, uuid4().hex)
        results.append((op, proof, json.dumps(reply)))
    if mode in ("correlated", "stale_replay", "shared_reset"):
        path.rename(p / "earlier.sqlite")
        g.enrol(path, [(*b[:8], 2) for a, b in rows])
        if mode == "shared_reset":
            path.rename(p / "advanced_fresh.sqlite")
            (p / "earlier.sqlite").rename(path)
    if mode == "offline":
        path.rename(p / "offline.sqlite")
    return results


def release(p, mode, rows, saved):
    records = []
    for a, b in rows:
        op = g.r.operation_id(b)
        proof, reply = saved[op]
        require((g.provenance(p, b) or "") == proof)

        def advance():
            with locked(p / "fresh.sqlite") as c:
                c.execute(
                    "UPDATE current SET binding=? WHERE op=?",
                    (g.r.encode((*b[:8], 2)), op),
                )

        result = g.release(
            p,
            b,
            replay=tuple(json.loads(reply))
            if mode in ("replay", "stale_replay")
            else None,
            between=advance if mode == "late_advance" else None,
        )
        records.append((op, result, b))
    if mode == "offline":
        require(not (p / "fresh.sqlite").exists())
        (p / "offline.sqlite").rename(p / "fresh.sqlite")
    for op, result, b in records:
        retry = g.release(p, b)
        if retry == "accepted":
            require(g.release(p, b) == "retry")
        yield op, result, retry


def run(root, phase):
    data = list(inputs())
    with PRIOR.open() as f:
        prior = [
            (x["mode"], x["order"], x["action"], x["operation"])
            for x in csv.DictReader(f)
            if x["mode"] in ("paired", "correlated") and x["successor"] == "accepted"
        ]
    require(
        len(set(prior)) == 96
        and sorted(prior)
        == sorted(
            (m, o, k, g.r.operation_id(a))
            for m in ("paired", "correlated")
            for o in ORDERS
            for k, a, b in data
        )
    )
    require(phase in ("stage", "release"))
    staging = phase == "stage"
    if not staging:
        with (root / "stage.csv").open() as f:
            saved = {
                (m, o, k, op): (proof, reply)
                for m, o, k, op, proof, reply in list(csv.reader(f))[1:]
            }
    with (root / (phase + ".csv")).open("x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "mode",
                "order",
                "action",
                "operation",
                *(("proof", "prior_reply") if staging else ("first", "retry")),
            ]
        )
        for mode in MODES:
            for order in ORDERS:
                for kind in ("cancel", "final"):
                    rows = [(a, b) for k, a, b in data if k == kind]
                    p = root / f"{mode}_{order}_{kind}"
                    if staging:
                        results = stage(p, order, mode, rows)
                    else:
                        subset = {
                            op: v
                            for (m, o, k, op), v in saved.items()
                            if (m, o, k) == (mode, order, kind)
                        }
                        results = release(p, mode, rows, subset)
                    for result in results:
                        w.writerow([mode, order, kind, *result])
                    f.flush()
    print(phase, len(MODES) * len(ORDERS) * len(data))


if __name__ == "__main__":
    run(Path(sys.argv[2]), sys.argv[1])
