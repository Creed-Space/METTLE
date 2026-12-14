"""Cold-restart replays with disjoint stores per arm."""

import csv
from pathlib import Path
import sys

from evaluation.evidence import require
from evaluation.freshness import init
from evaluation.freshness_study import INC, MODES, seed
from evaluation.non_equivocation_study import inputs
from evaluation.unanimous import vote

ROUTES = {**MODES, "total_rollback": "BBB"}
CONTROLS = ("partition1", "partition2", "cut1", "cut2", "cut3")


def run(folder, phase, cases):
    start = phase == "stage"
    if start:
        init(folder / "empty")
    with (folder / (phase + ".csv")).open("x", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "mode",
                "key",
                "q",
                "event",
                "root",
                "slots",
                "statuses",
                "released",
                "certificate",
            ]
        )
        for mode in (*ROUTES, *CONTROLS):
            p = folder / mode
            before = p / "before"
            if start:
                seed(p, cases)
                if mode in ROUTES:
                    seed(before, cases)
            full = dict.fromkeys("JKL", p)
            images = {"C": p, "B": before, "E": folder / "empty"}
            route = ROUTES.get(
                mode, "JKL"[int(mode[-1]) :] if mode.startswith("partition") else "CCC"
            )
            if mode in ROUTES:
                active = {n: images[r] for n, r in zip("JKL", route) if r != "-"}
            else:
                active = dict.fromkeys(
                    route if mode.startswith("partition") else "JKL", p
                )
            for case, a, b, first, second, reset in cases:

                def attempt(event, entry, slots, paths, cut=None, restore=""):
                    statuses = [
                        vote(
                            before if n in restore else p,
                            paths,
                            case,
                            n,
                            INC,
                            entry,
                            cut,
                        )
                        for n in slots
                    ]
                    releases = "".join(
                        n for n, s in zip(slots, statuses) if s in ("signed", "retry")
                    )
                    out.writerow(
                        [
                            mode,
                            case[0],
                            case[2],
                            event,
                            entry[2],
                            slots,
                            " ".join(statuses),
                            releases,
                            int(len(releases) >= case[2]),
                        ]
                    )

                if start:
                    if mode.startswith("partition"):
                        attempt("original", a, first, full)
                    else:
                        cut = (
                            int(mode[-1])
                            if mode.startswith("cut")
                            else 2
                            if mode == "lagging_peer"
                            else None
                        )
                        attempt("original", a, first, full, cut)
                elif mode in ROUTES:
                    attempt("sibling", b, second, active, restore=reset)
                    if mode in ("lagging_peer", "two_rollback"):
                        attempt("repair", a, first, active, restore=reset)
                elif mode.startswith("partition"):
                    child = (2, a[2], case[0] + ":child", "XYZ")
                    attempt("receipt", a, first, active)
                    attempt("new", child, first, active)
                    attempt("healed", child, first, full)
                else:
                    attempt("partial_read", a, first, dict.fromkeys("JK", p))
                    attempt("healed", a, first, full)
                    attempt("receipt", a, first, dict.fromkeys("JK", p))


if __name__ == "__main__":
    phase, root = sys.argv[1:]
    cases = list(inputs())
    require(
        phase in ("stage", "recover")
        and len({r[0][0] for r in cases}) == len(cases) == 48
    )
    run(Path(root), phase, cases)
