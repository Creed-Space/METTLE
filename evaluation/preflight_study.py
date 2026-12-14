"""Reconstruct pre-probe snapshots and reopen after rejected or interrupted writes."""

from contextlib import closing
import csv
import json
from pathlib import Path
import sys

from evaluation.evidence import require
from evaluation.freshness import db, mark
from evaluation.freshness_study import INC, seed
from evaluation.non_equivocation_study import inputs
from evaluation.preflight import vote
from evaluation.unanimous import record

BASE = Path("output/suite13-unanimous-20261214")
MODES = ("two_rollback", "lagging_peer", "total_rollback", "change", "interrupt")


def setup(p, cases, mode):
    seed(p, cases)
    survivor = {"two_rollback": "L", "lagging_peer": "K"}.get(mode)
    if survivor:
        with closing(db(p, survivor)) as c, c:
            for case, a, _, first, *_ in cases:
                for n in first:
                    c.execute(
                        "UPDATE marks SET inc=?,n=?,head=? WHERE k=? AND slot=?",
                        (*mark(case, n, INC, [a]), case[0], n),
                    )
        if mode == "two_rollback":
            with closing(db(p, "local")) as c, c:
                for case, a, _, first, _, reset in cases:
                    for n in set(first) - set(reset):
                        c.execute(
                            "UPDATE journals SET entries=? WHERE k=? AND slot=?",
                            (json.dumps([a]), case[0], n),
                        )


def run(folder, phase, cases):
    with (BASE / "stage.csv").open() as f:
        old = {(r["mode"], r["key"]): r for r in csv.DictReader(f)}
    with (BASE / "recover.csv").open() as f:
        prior = {
            (r["mode"], r["key"]): r
            for r in csv.DictReader(f)
            if r["event"] == "sibling"
        }
    with (folder / (phase + ".csv")).open("x", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "arm",
                "mode",
                "key",
                "point",
                "threshold",
                "original",
                "slots",
                "statuses",
                "released",
                "passed",
                "residue",
            ]
        )
        for arm in ("sequential", "atomic"):
            for mode in MODES:
                p = folder / (arm + "_" + mode)
                if phase == "probe":
                    setup(p, cases, mode)
                paths = dict.fromkeys("JKL", p)
                for i, (case, a, b, first, second, reset) in enumerate(cases):
                    key = case[0]
                    control = mode in ("change", "interrupt")
                    point = "JKL"[i % 3] if control else ""
                    original = ""
                    if not control:
                        prev = old[mode, key]
                        require(
                            prev["root"] == a[2] and prior[mode, key]["root"] == b[2]
                        )
                        original = prev["certificate"]
                    slots = "X" if control else second if phase == "probe" else first
                    threshold = 1 if control else case[2]
                    kwargs = {"atomic": arm == "atomic"}
                    entry = a
                    if phase == "probe":
                        entry = b
                        if mode == "change":

                            def inject():
                                require(
                                    record(
                                        p,
                                        point,
                                        key,
                                        "X",
                                        mark(case, "X", INC, []),
                                        mark(case, "X", INC, [a]),
                                    )
                                )

                            kwargs["after_check"] = inject
                        elif mode == "interrupt":
                            kwargs["cut"] = i % 3 + 1
                    results = [
                        vote(p, paths, case, n, INC, entry, **kwargs) for n in slots
                    ]
                    releases = "".join(
                        n
                        for n, status in zip(slots, results)
                        if status in ("signed", "retry")
                    )
                    residue = []
                    for node in "JKL" if phase == "probe" else "":
                        with closing(db(p, node)) as c:
                            for n, head in c.execute(
                                "SELECT slot,head FROM transitions WHERE k=?", (key,)
                            ):
                                if (
                                    head == mark(case, n, INC, [b])[2]
                                    and n not in releases
                                ):
                                    residue.append(node + n)
                    out.writerow(
                        [
                            arm,
                            mode,
                            key,
                            point,
                            threshold,
                            original,
                            slots,
                            " ".join(results),
                            releases,
                            int(len(releases) >= threshold),
                            " ".join(residue),
                        ]
                    )


if __name__ == "__main__":
    phase, root = sys.argv[1:]
    cases = list(inputs())
    require(
        phase in ("probe", "recover")
        and len({c[0][0] for c in cases}) == len(cases) == 48
    )
    run(Path(root), phase, cases)
