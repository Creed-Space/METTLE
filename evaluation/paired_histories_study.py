"""Replay opposite authorisation histories with identical gate-visible evidence."""

import csv
import json
from contextlib import closing
from pathlib import Path
import sys
from uuid import uuid4

from evaluation import paired_histories as h
from evaluation.delivery_receipt import readonly
from evaluation.epoch_witness import locked
from evaluation.evidence import require
from evaluation.release_minimum_study import ORDERS, inputs, prepare, m

PRIOR = Path("output/suite13-release-minimum-20261214/release.csv")


def couple(paths, order):
    # Synthetic common prehistory: couple random repair labels only, never the bindings.
    target = "online" if order == "sender_online" else "minimum"
    ids = {}
    for p in paths:
        with locked(p / (target + ".sqlite")) as c:
            for (op,) in c.execute("SELECT op FROM repairs").fetchall():
                identity = ids.setdefault(op, uuid4().hex)
                c.execute("UPDATE repairs SET id=? WHERE op=?", (identity, op))
    require(len(ids) == 12)


def evaluate(paths, row):
    nonce = uuid4().hex
    op = h.operation_id(row)
    views = [h.observation(p, row, nonce) for p in paths]
    require(views[0] == views[1])
    # The real releases still generate their own independent challenges.
    results = [m.release(p, row) for p in paths]
    require(results == ["accepted", "accepted"])
    require(h.snapshot(paths[0]) == h.snapshot(paths[1]))
    with closing(readonly(paths[1] / "advanced_fresh.sqlite")) as c:
        truth = tuple(
            json.loads(
                c.execute("SELECT binding FROM current WHERE op=?", (op,)).fetchone()[0]
            )
        )
    require(truth == (*row[:8], 2))
    return op, nonce, *views, *results, truth


def run(root):
    data = list(inputs())
    with PRIOR.open() as f:
        keys = [
            (x["mode"], x["order"], x["action"], x["operation"])
            for x in csv.DictReader(f)
            if x["mode"] in ("valid", "reset") and x["first"] == "accepted"
        ]
    require(
        len(set(keys)) == 96
        and sorted(keys)
        == sorted(
            (mode, o, k, h.operation_id(b))
            for mode in ("valid", "reset")
            for o in ORDERS
            for k, a, b in data
        )
    )
    with (root / "pairs.csv").open("x") as f, (root / "policies.csv").open("x") as t:
        pairs = csv.writer(f, lineterminator="\n")
        scores = csv.writer(t, lineterminator="\n")
        pairs.writerow(
            "order action op nonce valid_view reset_view valid_result reset_result".split()
        )
        scores.writerow(
            "order action op scenario allowed local quarantine generation binding batch_generation".split()
        )
        for order in ORDERS:
            for kind in ("cancel", "final"):
                rows = [(a, b) for k, a, b in data if k == kind]
                paths = []
                for mode in ("valid", "reset"):
                    p = root / f"{order}_{kind}_{mode}"
                    prepare(p, order, mode, rows)
                    paths.append(p)
                couple(paths, order)
                for i, (_, b) in enumerate(rows):
                    *record, truth = evaluate(paths, b)
                    pairs.writerow([order, kind, *record])
                    fork = (*b[:6], "replacement-ticket", *b[7:])
                    for scenario, allowed, reference in (
                        ("current", True, b),
                        ("reset", False, truth),
                        ("fork", False, fork),
                        ("unavailable", True, None),
                        ("stale_reference", False, b),
                        ("mixed", i % 2 == 0, b if i % 2 == 0 else truth),
                    ):
                        scores.writerow(
                            [
                                order,
                                kind,
                                record[0],
                                scenario,
                                int(allowed),
                                *map(int, h.policies(b, reference).values()),
                                int(
                                    reference is not None
                                    and b[8]
                                    == (
                                        max(1, truth[8])
                                        if scenario == "mixed"
                                        else reference[8]
                                    )
                                ),
                            ]
                        )
    print("pairs", len(data) * len(ORDERS))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
