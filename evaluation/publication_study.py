"""Publish pending votes, reopen in another process, then probe rollback."""

from contextlib import closing
import csv
import json
from pathlib import Path
import sqlite3
import sys

from evaluation.archive_floor import connect, create, lookup, publish, recover
from evaluation.corroborated_study import cases, stage
from evaluation.evidence import require
from evaluation.freshness import history
from evaluation.freshness_study import INC, seed
from evaluation.preflight import vote
from evaluation.publication import init, enqueue, step

PRIOR = Path("output/suite13-archive-floor-20261214")
MODES = (
    "clean",
    "intent",
    "uncommitted",
    "persist",
    "ack",
    "delivery",
    "outage",
    "rollback_ack",
    "outage_ack",
)


def snapshot(p, case):
    with (
        closing(connect(p / "sender.sqlite")) as s,
        closing(connect(p / "floor.sqlite")) as f,
        closing(connect(p / "receiver.sqlite")) as r,
    ):
        ack, done = s.execute(
            "SELECT ack,done FROM pending WHERE k=?", (case[0],)
        ).fetchone()
        n, head = lookup(f, case, "Y", INC)
        effects = r.execute(
            "SELECT n,head,attempts FROM effects WHERE k=?", (case[0],)
        ).fetchall()
        require(len(effects) <= 1)
        if effects:
            require(effects[0][:2] == (n, head) and ack == head)
        return (
            n,
            int(ack is not None),
            len(effects),
            effects[0][2] if effects else 0,
            done,
        )


def prepare(root, rows):
    truth = root / "pre_loss"
    seed(truth, rows)
    create(root / "older.sqlite")
    for mode in MODES:
        init(root / mode)
    with closing(
        sqlite3.connect(
            (PRIOR / "pre_loss/local.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as source:
        for case, *_ in rows:
            log = json.loads(
                source.execute(
                    "SELECT entries FROM journals WHERE k=? AND slot='Y' AND inc=?",
                    (case[0], INC),
                ).fetchone()[0]
            )
            require(len(log) == 3)
            for entry in log[:2]:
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
            require(
                publish(root / "older.sqlite", case, "Y", INC, log[:1]) == "published"
            )
            for mode in MODES:
                p = root / mode
                require(
                    publish(p / "floor.sqlite", case, "Y", INC, log[:2]) == "published"
                )
                enqueue(p, case, "Y", INC, log)
    for condition in ("retained", "reverted"):
        for n in "JKL":
            stage(root / (condition + "_" + n), rows, "current_child", n)


def run(root, phase):
    rows = cases()
    require(phase in ("stage", "recover"))
    if phase == "stage":
        prepare(root, rows)
    with (root / (phase + ".csv")).open("x", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            ["mode", "key", "status", "floor", "ack", "effects", "attempts", "done"]
        )
        for mode in MODES:
            p = root / mode
            for case, *_ in rows:
                args = (p, case, "Y", INC)
                if phase == "stage":
                    if mode == "outage":
                        status = step(*args, authority=root / "offline.sqlite")
                    else:
                        status = step(
                            *args, cut="ack" if mode.endswith("_ack") else mode
                        )
                else:
                    if mode in ("outage", "outage_ack", "rollback_ack"):
                        path = root / (
                            "older.sqlite"
                            if mode == "rollback_ack"
                            else "offline.sqlite"
                        )
                        held = step(*args, authority=path)
                        require(
                            held
                            == ("fenced" if mode == "rollback_ack" else "unavailable")
                        )
                        require(snapshot(p, case)[2] == 0)
                        out.writerow(
                            [mode + "_held", case[0], held, *snapshot(p, case)]
                        )
                    status = step(*args)
                    require(step(*args) == "complete")
                out.writerow([mode, case[0], status, *snapshot(p, case)])
    if phase == "recover":
        with (root / "probes.csv").open("x", newline="") as f:
            out = csv.writer(f)
            out.writerow(["condition", "survivor", "key", "status"])
            for condition in ("retained", "reverted"):
                path = (
                    root / "persist" / "floor.sqlite"
                    if condition == "retained"
                    else root / "older.sqlite"
                )
                for n in "JKL":
                    folder = root / (condition + "_" + n)
                    for case, *_ in rows:
                        entries = history(folder, case[0], "Y", INC)
                        out.writerow(
                            [
                                condition,
                                n,
                                case[0],
                                recover(path, folder, case, "Y", INC, entries),
                            ]
                        )


if __name__ == "__main__":
    run(Path(sys.argv[2]), sys.argv[1])
