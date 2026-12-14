"""Rebuild the stalled Y receipts, rotate the survivor, reopen and attempt repair."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
import json
from pathlib import Path
import sqlite3
import sys
from threading import Barrier

from evaluation.corroborated import repair
from evaluation.evidence import require
from evaluation.freshness import db, mark
from evaluation.freshness_study import INC, seed
from evaluation.non_equivocation_study import inputs
from evaluation.preflight import vote

BASE = Path("output/suite13-preflight-20261214")
SOURCE = Path("output/suite13-unanimous-20261214/two_rollback/J.sqlite")
MODES = (
    "exact",
    "missing_archive",
    "wrong_archive",
    "stale_local",
    "wrong_local",
    "no_survivor",
    "dissent",
    "duplicate",
    "rival",
    "interrupt",
    "common_rollback",
    "current_child",
    "stale_archive",
)


def cases():
    with (BASE / "recover.csv").open() as f:
        failed = {
            r["key"]
            for r in csv.DictReader(f)
            if r["arm"] == "atomic"
            and r["mode"] == "two_rollback"
            and r["passed"] == "0"
        }
    rows = [r for r in inputs() if r[0][0] in failed]
    require(len(rows) == 12 and all(r[3:] == ("XY", "XZ", "X") for r in rows))
    return rows


def fixture(a, b, mode):
    child = (2, a[2], "child:" + a[2], "XYZ")
    local = (
        [b]
        if mode == "wrong_local"
        else [a, child]
        if mode in ("current_child", "stale_archive")
        else [a]
    )
    return local, child


def stage(p, rows, mode, survivor):
    seed(p, rows)
    with (
        closing(
            sqlite3.connect(SOURCE.resolve().as_uri() + "?mode=ro", uri=True)
        ) as source,
        closing(sqlite3.connect(p / "archive.sqlite")) as arc,
        arc,
    ):
        arc.execute(
            "CREATE TABLE receipts(k TEXT,slot TEXT,inc TEXT,n INTEGER,head TEXT)"
        )
        for case, a, b, *_ in rows:
            k = case[0]
            saved = source.execute(
                "SELECT inc,n,head FROM transitions WHERE k=? AND slot='Y' AND n=1",
                (k,),
            ).fetchall()
            require(saved == [mark(case, "Y", INC, [a])])
            if mode == "missing_archive":
                continue
            if mode == "wrong_archive":
                saved = [mark(case, "Y", INC, [b])]
            if mode in ("stale_local", "current_child"):
                with closing(db(p.parent / "pre_loss", "K")) as evidence:
                    child = evidence.execute(
                        "SELECT inc,n,head FROM transitions WHERE k=? AND slot='Y' AND n=2",
                        (k,),
                    ).fetchone()
                    require(child == mark(case, "Y", INC, [a, fixture(a, b, mode)[1]]))
                    saved.append(child)
            arc.executemany(
                "INSERT INTO receipts VALUES (?,'Y',?,?,?)", [(k, *r) for r in saved]
            )
    with closing(db(p, "local")) as c, c:
        for case, a, b, *_ in rows:
            local, _ = fixture(a, b, mode)
            for slot, entries in (("X", [a]), ("Y", local)):
                c.execute(
                    "UPDATE journals SET entries=? WHERE k=? AND slot=?",
                    (json.dumps(entries), case[0], slot),
                )
    for n in "JKL":
        with closing(db(p, n)) as c, c:
            for case, a, b, *_ in rows:
                local, _ = fixture(a, b, mode)
                entries = local if n == survivor and mode != "no_survivor" else []
                if mode == "dissent" and n == next(x for x in "JKL" if x != survivor):
                    entries = [b]
                for slot, log in (("X", [a]), ("Y", entries)):
                    c.execute(
                        "UPDATE marks SET inc=?,n=?,head=? WHERE k=? AND slot=?",
                        (*mark(case, slot, INC, log), case[0], slot),
                    )


def run(root, phase):
    rows = cases()
    if phase == "stage":
        # Establish the real second vote before modelling loss of its evidence.
        truth = root / "pre_loss"
        seed(truth, rows)
        for case, a, b, *_ in rows:
            for entry in (a, fixture(a, b, "current_child")[1]):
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
            for n in "JKL":
                stage(root / (mode + "_" + n), rows, mode, n)
        return
    require(phase == "recover")
    with (
        (root / "results.csv").open("x", newline="") as f,
        ThreadPoolExecutor(2) as pool,
    ):
        out = csv.writer(f)
        out.writerow(
            [
                "mode",
                "survivor",
                "key",
                "result",
                "competitor",
                "writes",
                "xy_original",
                "stale_repair",
            ]
        )
        for mode in MODES:
            for n in "JKL":
                p = root / (mode + "_" + n)
                for i, (case, a, b, *_) in enumerate(rows):
                    local, _ = fixture(a, b, mode)
                    other = ""
                    if mode in ("duplicate", "rival"):
                        barrier = Barrier(2, timeout=15)

                        def race(proposal):
                            return repair(
                                p, case, "Y", INC, proposal, gate=barrier.wait
                            )

                        proposals = [local, local if mode == "duplicate" else [b]]
                        if i % 2:
                            proposals.reverse()
                        results = list(pool.map(race, proposals))
                        result, other = results[:: (-1 if i % 2 else 1)]
                    else:
                        result = repair(
                            p, case, "Y", INC, local, cut=mode == "interrupt"
                        )
                    writes = 0
                    for node in "JKL":
                        with closing(db(p, node)) as c:
                            writes += c.execute(
                                "SELECT COUNT(*) FROM transitions WHERE k=?", (case[0],)
                            ).fetchone()[0]
                    readback = [
                        vote(p, dict.fromkeys("JKL", p), case, s, INC, a, atomic=True)
                        for s in "XY"
                    ]
                    out.writerow(
                        [
                            mode,
                            n,
                            case[0],
                            result,
                            other,
                            writes,
                            int(readback == ["retry", "retry"]),
                            int(
                                mode in ("stale_local", "common_rollback")
                                and writes > 0
                            ),
                        ]
                    )


if __name__ == "__main__":
    run(Path(sys.argv[2]), sys.argv[1])
