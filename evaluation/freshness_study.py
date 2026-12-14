"""Paired cold-restart trials. Each arm has disjoint storage."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
from pathlib import Path
import sys
from threading import Barrier

from evaluation.decoder_study import digest
from evaluation.evidence import require
from evaluation.freshness import db, history, init, mark, replace, vote
from evaluation.non_equivocation_study import inputs

# C = current, B = before first vote, E = empty, - = disconnected
MODES = dict(
    intact="CCC",
    one_down="-CC",
    two_down="--C",
    lost="EEE",
    one_rollback="BCC",
    two_rollback="BBC",
    lagging_peer="BCC",
)
INC = "original"


def seed(p, cases):
    init(p)
    slots = [(case, n) for case, *_ in cases for n in "XYZ"]
    with closing(db(p, "local")) as c, c:
        c.executemany(
            "INSERT INTO journals VALUES (?,?,?,'[]')",
            [(case[0], n, INC) for case, n in slots],
        )
    for node in "JKL":
        with closing(db(p, node)) as c, c:
            c.executemany(
                "INSERT INTO marks VALUES (?,?,?,?,?)",
                [(case[0], n, *mark(case, n, INC, [])) for case, n in slots],
            )


def stage(folder, cases):
    init(folder / "empty")
    with (folder / "stage.csv").open("x", newline="") as f:
        out = csv.writer(f)
        out.writerow(["key", "mode", "root", "votes", "stores"])
        for mode in MODES:
            p = folder / mode
            seed(p, cases)
            seed(p / "before", cases)
            nodes = "JK" if mode == "lagging_peer" else "JKL"
            for case, old, _, first, _, _ in cases:
                for n in first:
                    require(
                        vote(p, dict.fromkeys(nodes, p), case, n, INC, old) == "signed"
                    )
                out.writerow([case[0], mode, old[2], first, nodes])


def replay(folder, cases):
    with (folder / "recover.csv").open("x", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "key",
                "q",
                "mode",
                "reset",
                "root",
                "targets",
                "statuses",
                "votes",
                "certificate",
            ]
        )
        for mode, route in MODES.items():
            p = folder / mode
            images = {"C": p, "B": p / "before", "E": folder / "empty"}
            paths = {n: images[r] for n, r in zip("JKL", route) if r != "-"}
            for case, old, new, first, second, reset in cases:
                for n in first:
                    require(history(p, case[0], n, INC) == [list(old)])
                results = {
                    n: vote(p / "before" if n in reset else p, paths, case, n, INC, new)
                    for n in second
                }
                votes = "".join(
                    n for n, status in results.items() if status in ("signed", "retry")
                )
                out.writerow(
                    [
                        case[0],
                        case[2],
                        mode,
                        reset,
                        new[2],
                        second,
                        " ".join(results.values()),
                        votes,
                        int(len(votes) >= case[2]),
                    ]
                )


def recovery(folder, cases):
    with (
        (folder / "repair.csv").open("x", newline="") as f,
        ThreadPoolExecutor(2) as pool,
    ):
        out = csv.writer(f)
        out.writerow(
            ["key", "mode", "slot", "replacement", "retired", "child", "retry"]
        )
        for mode in ("intact", "one_down", "two_down"):
            p = folder / mode
            paths = dict.fromkeys("JKL", p)
            # Distinct replacement machines so local SQLite locks cannot serialize the pair.
            for n in "XY":
                init(p / n)
            for case, old, new, *_ in cases:
                child = (2, old[2], digest([case[0], "child"]), "XYZ")
                if mode == "two_down":
                    held = vote(p, {"L": p}, case, "X", INC, child)
                    resumed = vote(p, paths, case, "X", INC, child)
                    out.writerow([case[0], mode, "X", "", "", held, resumed])
                    continue
                barrier = Barrier(2)

                def restore(n):
                    backup = history(p, case[0], n, INC)
                    if mode == "one_down" and n == "Y":
                        backup = None
                    barrier.wait(timeout=15)
                    return replace(p / n, paths, case, n, INC, INC + "/1", backup)

                outcomes = list(pool.map(restore, "XY"))
                for n, status in zip("XY", outcomes):
                    retired = vote(p, paths, case, n, INC, old)
                    result = vote(p / n, paths, case, n, INC + "/1", child)
                    retry = vote(p / n, paths, case, n, INC + "/1", child)
                    out.writerow([case[0], mode, n, status, retired, result, retry])


if __name__ == "__main__":
    phase, root = sys.argv[1:]
    cases = list(inputs())
    require(len(set(c[0][0] for c in cases)) == len(cases) == 48)
    if phase == "stage":
        stage(Path(root), cases)
    elif phase == "recover":
        replay(Path(root), cases)
        recovery(Path(root), cases)
    else:
        raise ValueError(phase)
