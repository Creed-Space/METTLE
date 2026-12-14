"""Pair both publication orders with the previous joint rollback keys."""

from contextlib import closing
import csv
from itertools import product
import json
from pathlib import Path
import sys

from evaluation.corroborated_study import cases
from evaluation.decision_checkpoint import decide, enrol
from evaluation.delivery_receipt import readonly
from evaluation.evidence import require
from evaluation.freshness_study import INC
from evaluation.grant_witness_study import prepare
from evaluation.retained_finalisation_study import FLOOR, SOURCE

PRIOR = Path("output/suite13-grant-witness-20261214")
MODES = ("published", "delay", "delay_clean", "joint", "outage", "ack", "claim")


def scenarios():
    for order, mode, action in product(("late", "early"), MODES, ("cancel", "final")):
        if mode == "claim" and order == "late":
            continue
        yield order, mode, action


def run(root, phase):
    rows = cases()
    with (PRIOR / "recover.csv").open() as f:
        failed = {
            (r["mode"], r["key"])
            for r in csv.DictReader(f)
            if r["mode"].startswith("joint_") and r["probe"] == "final"
        }
    require(
        failed
        == {("joint_" + a, row[0][0]) for a in ("cancel", "final") for row in rows}
    )
    with closing(readonly(SOURCE / "sender.sqlite")) as c:
        logs = {
            k: json.loads(raw)
            for k, raw in c.execute("SELECT k,entries FROM pending WHERE done=1")
        }
    start = phase == "stage"
    require(start or phase == "recover")
    with (root / (phase + ".csv")).open("x", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            ["order", "mode", "action", "key"]
            + (["initial"] if start else ["alternate", "primary_retry", "second_retry"])
        )
        for order, mode, action in scenarios():
            p = root / ("_".join((order, mode, action)))
            path = p / "checkpoint.sqlite"
            image = p / "image"
            if start:
                prepare(p, rows, logs, "normal")
                enrol(path, p)
                if mode in ("published", "delay", "joint", "claim"):
                    prepare(image, rows, logs, "normal")
                    if mode == "joint":
                        enrol(image / "checkpoint.sqlite", image)
            for case, *_ in rows:
                key = case[0]
                args = (FLOOR, case, "Y", INC, logs[key], 0, "original")
                opts = {"cancel": action == "cancel", "early": order == "early"}
                prefix = [order, mode, action, key]
                if start:
                    cut = {
                        "delay": "publication",
                        "delay_clean": "publication",
                        "claim": "claim",
                        "ack": "ack",
                    }.get(mode)
                    status = decide(
                        root / "offline.sqlite" if mode == "outage" else path,
                        p,
                        *args,
                        cut=cut,
                        **opts,
                    )
                    out.writerow([*prefix, status])
                else:
                    probe = "-"
                    if image.exists():
                        alternate = (
                            image / "checkpoint.sqlite" if mode == "joint" else path
                        )
                        probe = decide(alternate, image, *args, early=order == "early")
                    retry = decide(path, p, *args, **opts)
                    again = decide(path, p, *args, **opts)
                    out.writerow([*prefix, probe, retry, again])


if __name__ == "__main__":
    run(Path(sys.argv[2]), sys.argv[1])
