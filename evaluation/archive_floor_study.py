"""Stage isolated restoration images, close, then replay against retained floors."""

from contextlib import closing
import csv
import json
from pathlib import Path
import sqlite3
import sys

from evaluation.archive_floor import create, publish, recover, connect, lookup
from evaluation.corroborated import repair
from evaluation.corroborated_study import cases, stage, fixture
from evaluation.evidence import require
from evaluation.freshness import db, history
from evaluation.freshness_study import INC, seed
from evaluation.preflight import vote

PRIOR = Path("output/suite13-corroborated-20261214")
MODES = {
    "rollback": "common_rollback",
    "current": "current_child",
    "extension": "current_child",
    "missing": "current_child",
    "no_survivor": "no_survivor",
    "missing_archive": "missing_archive",
    "fork": "current_child",
    "prefix_fork": "current_child",
    "height_only": "current_child",
    "shared_rollback": "common_rollback",
    "lag_window": "current_child",
}


def prepare(root, rows):
    retained = root / "retained"
    retained.mkdir()
    truth = root / "pre_loss"
    seed(truth, rows)
    # The publisher reads prior committed histories, not reconstructed trial state.
    with closing(
        sqlite3.connect(
            (PRIOR / "pre_loss/local.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as source:
        for mode in MODES:
            create(retained / (mode + ".sqlite"))
        for case, a, b, *_ in rows:
            log = json.loads(
                source.execute(
                    "SELECT entries FROM journals WHERE k=? AND slot='Y' AND inc=?",
                    (case[0], INC),
                ).fetchone()[0]
            )
            require(log == [list(a), list(fixture(a, b, "current_child")[1])])
            for entry in [*log, (3, log[-1][2], "third:" + case[0], "XYZ")]:
                require(
                    vote(
                        truth,
                        dict.fromkeys("JKL", truth),
                        case,
                        "Y",
                        INC,
                        entry,
                        atomic=True,
                    )
                    == "signed"
                )
            for mode in MODES:
                if mode == "missing":
                    continue
                if mode in ("fork", "height_only"):
                    anchor = [a, (2, a[2], "alternate:" + case[0], "XYZ")]
                elif mode == "prefix_fork":
                    anchor = [b]
                elif mode in (
                    "extension",
                    "shared_rollback",
                    "lag_window",
                    "no_survivor",
                    "missing_archive",
                ):
                    anchor = [a]
                else:
                    anchor = log
                path = retained / (mode + ".sqlite")
                require(publish(path, case, "Y", INC, anchor) == "published")
    for mode, source_mode in MODES.items():
        for n in "JKL":
            stage(root / (mode + "_" + n), rows, source_mode, n)


def run(root, phase):
    rows = cases()
    if phase == "stage":
        return prepare(root, rows)
    require(phase == "recover")
    with (root / "results.csv").open("x", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "mode",
                "survivor",
                "key",
                "floor",
                "offered",
                "result",
                "writes",
                "readback",
            ]
        )
        for mode in MODES:
            path = root / "retained" / (mode + ".sqlite")
            for n in "JKL":
                p = root / (mode + "_" + n)
                for case, *_ in rows:
                    log = history(p, case[0], "Y", INC)
                    with closing(connect(path)) as c:
                        floor = lookup(c, case, "Y", INC)
                    if mode == "height_only":
                        require(floor and len(log) >= floor[0])
                        status = repair(p, case, "Y", INC, log)
                    else:
                        status = recover(path, p, case, "Y", INC, log)
                    writes = 0
                    for node in "JKL":
                        with closing(db(p, node)) as c:
                            writes += c.execute(
                                "SELECT count(*) FROM transitions WHERE k=?", (case[0],)
                            ).fetchone()[0]
                    check = vote(
                        p, dict.fromkeys("JKL", p), case, "Y", INC, log[-1], atomic=True
                    )
                    out.writerow(
                        [
                            mode,
                            n,
                            case[0],
                            floor[0] if floor else "",
                            len(log),
                            status,
                            writes,
                            check,
                        ]
                    )


if __name__ == "__main__":
    run(Path(sys.argv[2]), sys.argv[1])
