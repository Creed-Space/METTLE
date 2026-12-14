"""Reopen retained minima against the paired failures of the receiver freshness study."""

import csv
from pathlib import Path
import sys

from evaluation import receiver_minimum as rx
from evaluation.evidence import require
from evaluation.receiver_freshness_study import inputs

PRIOR = Path("output/suite13-receiver-freshness-20261214/recover.csv")
EXPOSED = ("silent", "trust_first", "stale_resume", "joint_reset")
HELD = ("disconnect", "cut", "first")
MODES = ("seen", "ack_lost", *HELD, *EXPOSED)


def stage(p, mode, rows):
    rx.gate.provision(p, [b for a, b in rows])
    rx.gate.provision(p / "previous", [a for a, b in rows])
    rx.init(p)
    if mode in ("first", "trust_first"):
        return
    for a, b in rows:
        require(rx.sync(p, a) == "retained")
    if mode in ("disconnect", "cut", "stale_resume"):
        require(rx.disconnect(p) == "paused")
    if mode == "joint_reset":
        rx.init(p / "previous")
        for a, b in rows:
            require(rx.sync(p / "previous", a) == "retained")
    for a, b in rows:
        if mode in ("seen", "joint_reset"):
            require(rx.sync(p, b) == "retained")
        if mode == "ack_lost":
            require(rx.sync(p, b, cut="ack") == "ack_lost")
        if mode == "cut":
            require(rx.sync(p, b, cut="commit") == "interrupted")
    if mode == "joint_reset":
        (p / "minimum.sqlite").rename(p / "advanced.sqlite")
        (p / "previous/minimum.sqlite").rename(p / "minimum.sqlite")


def recover(p, mode, a, b):
    if mode in ("trust_first", "stale_resume"):
        require(rx.sync(p, a) == "retained")
    old = rx.receive(
        p,
        a,
        issuer=p / "previous/issuer.sqlite",
        evidence=p / "previous/evidence.sqlite",
    )
    probe = rx.receive(p, b)
    update = rx.sync(p, b)
    result = rx.receive(p, b)
    retry = rx.receive(p, b)
    observed = (old, probe, update, result, retry)
    if mode in EXPOSED:
        expected = ("accepted", "ahead", "terminal", "ahead", "ahead")
    elif mode in HELD:
        reason = "unknown" if mode == "first" else "paused"
        expected = (reason, reason, "retained", "accepted", "retry")
    else:
        expected = ("below", "accepted", "terminal", "retry", "retry")
    require(observed == expected)
    return observed


def run(root, phase):
    data = list(inputs())
    with PRIOR.open() as f:
        failures = [
            (r["source"], r["operation"])
            for r in csv.DictReader(f)
            if r["mode"] == "both_stale" and r["original"] == "accepted"
        ]
    require(
        len(failures) == len(set(failures)) == 24
        and sorted(failures)
        == sorted((action, rx.operation_id(a)) for action, a, b in data)
    )
    require(phase in ("stage", "recover"))
    results = []
    for mode in MODES:
        for action in ("cancel", "final"):
            rows = [(a, b) for kind, a, b in data if kind == action]
            p = root / (mode + "_" + action)
            if phase == "stage":
                stage(p, mode, rows)
            else:
                for a, b in rows:
                    results.append(
                        (mode, action, rx.operation_id(a), *recover(p, mode, a, b))
                    )
    if results:
        with (root / "recover.csv").open("x") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(
                "mode action operation obsolete current sync after retry".split()
            )
            w.writerows(results)
    print(phase, len(data) * len(MODES))


if __name__ == "__main__":
    run(Path(sys.argv[2]), sys.argv[1])
