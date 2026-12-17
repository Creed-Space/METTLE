"""Paired receiver knowledge schedules under shared authority rollback."""

import csv
from pathlib import Path
import sys

from evaluation import release_minimum as m
from evaluation.evidence import require
from evaluation.repair_provenance_study import ORDERS, inputs, stage

PRIOR = Path("output/suite13-repair-provenance-20261214-r2/release.csv")
VALID = ("valid", "first_valid", "offline_valid", "paused_valid")
STALE = (
    "seen",
    "silent",
    "first_stale",
    "offline_stale",
    "paused_stale",
    "reset",
    "cut",
)


def latest(mode, b):
    return b if mode in VALID else (*b[:8], 2)


def prepare(p, order, mode, rows):
    stage(p, order, "paired" if mode in VALID else "shared_reset", rows)
    path = p / "release"
    m.init(path)
    if mode.startswith("first"):
        return
    if mode == "reset":
        m.init(p / "previous")
    for a, b in rows:
        require(m.observe(path, b) == "retained")
        if mode == "reset":
            require(m.observe(p / "previous", b) == "retained")
        if mode in ("seen", "offline_stale", "reset", "cut"):
            result = m.observe(path, latest(mode, b), cut=mode == "cut")
            require(result == ("interrupted" if mode == "cut" else "retained"))
    if mode.startswith("paused"):
        require(m.floor.disconnect(path) == "paused")
    if mode.startswith("offline") or mode == "reset":
        (path / "minimum.sqlite").rename(path / "saved.sqlite")
        if mode == "reset":
            (p / "previous/minimum.sqlite").rename(path / "minimum.sqlite")


def probe(p, mode, rows):
    path = p / "release"
    results = [m.release(p, b) for a, b in rows]
    if mode.startswith("offline"):
        require(not (path / "minimum.sqlite").exists())
        (path / "saved.sqlite").rename(path / "minimum.sqlite")
    for (a, b), first in zip(rows, results, strict=True):
        if first in ("unknown", "paused"):
            require(m.observe(path, latest(mode, b)) == "retained")
        second = m.release(p, b)
        if second == "accepted":
            require(m.release(p, b) == "retry")
        yield m.floor.operation_id(b), first, second


def run(root, phase):
    data = list(inputs())
    with PRIOR.open() as f:
        prior = [
            (x["mode"], x["order"], x["action"], x["operation"])
            for x in csv.DictReader(f)
            if x["mode"] in ("paired", "shared_reset") and x["first"] == "accepted"
        ]
    require(
        len(set(prior)) == 96
        and sorted(prior)
        == sorted(
            (mode, o, k, m.floor.operation_id(b))
            for mode in ("paired", "shared_reset")
            for o in ORDERS
            for k, a, b in data
        )
    )
    require(phase in ("stage", "release"))
    results = []
    for mode in VALID + STALE:
        for order in ORDERS:
            for kind in ("cancel", "final"):
                rows = [(a, b) for k, a, b in data if k == kind]
                p = root / f"{mode}_{order}_{kind}"
                if phase == "stage":
                    prepare(p, order, mode, rows)
                else:
                    for result in probe(p, mode, rows):
                        results.append((mode, order, kind, *result))
    if results:
        with (root / "release.csv").open("x") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow("mode order action operation first retry".split())
            w.writerows(results)
    print(phase, len(data) * len(ORDERS) * len(VALID + STALE))


if __name__ == "__main__":
    run(Path(sys.argv[2]), sys.argv[1])
