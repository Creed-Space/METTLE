"""Replay archived position-three deliveries and simulated loss of evidence."""

from contextlib import closing
import csv
import json
from pathlib import Path
import sys
import sqlite3

from evaluation import publication as pub
from evaluation.archive_floor import create as create_floor, publish
from evaluation.corroborated_study import cases
from evaluation.delivery_receipt import create, readonly, recover, retain
from evaluation.evidence import require
from evaluation.freshness import db, history, mark
from evaluation.freshness_study import INC, seed
from evaluation.preflight import vote

PRIOR = Path("output/suite13-publication-20261214")
# Publisher, independently retained receipts, candidate height
MODES = {
    "publisher_rollback": ("old", "full", 2),
    "current": ("current", "full", 3),
    "current_with_old_publisher": ("old", "full", 3),
    "missing_file": ("current", "absent", 3),
    "missing_row": ("current", "empty", 3),
    "missing_floor": ("empty", "full", 3),
    "tip_fork": ("old", "fork", 3),
    "prefix_fork": ("old", "mixed", 3),
    "old_receipts": ("current", "early", 2),
    "joint_rollback": ("old", "early", 2),
    "export_gap": ("second", "early", 2),
    "valid_extension": ("current", "full", 4),
}


def evidence(root, rows):
    for name in ("full", "early", "empty", "fork", "mixed"):
        create(root / (name + ".sqlite"))
    create_floor(root / "no_floor.sqlite")
    for label in ("second", "alt2", "alt3"):
        pub.init(root / label)
    logs = {}
    with closing(readonly(PRIOR / "persist/sender.sqlite")) as source:
        for case, *_ in rows:
            k = case[0]
            args = (case, "Y", INC)
            raw, ack, done = source.execute(
                "SELECT entries,ack,done FROM pending WHERE k=? AND slot='Y' AND inc=?",
                (k, INC),
            ).fetchone()
            log = json.loads(raw)
            require(done and len(log) == 3 and ack == mark(*args, log)[2])
            logs[k] = log + [[4, log[-1][2], "fourth:" + k, "XYZ"]]
            for label, n in (("second", 2), ("alt2", 2), ("alt3", 3)):
                p = root / label
                offered = log[:n]
                if label != "second":
                    offered = offered[:-1] + [
                        [n, offered[-1][1], "alternate:" + k, "XYZ"]
                    ]
                require(publish(p / "floor.sqlite", *args, offered[:-1]) == "published")
                pub.enqueue(p, *args, offered)
                require(pub.step(p, *args) == "released")
            for name, src in (
                ("early", "second"),
                ("full", "second"),
                ("full", "persist"),
                ("fork", "alt3"),
                ("mixed", "alt2"),
                ("mixed", "persist"),
            ):
                receiver = (
                    (PRIOR if src == "persist" else root) / src / "receiver.sqlite"
                )
                require(
                    retain(root / (name + ".sqlite"), receiver, *args) == "retained"
                )
    return logs


def stage(root, rows):
    logs = evidence(root, rows)
    for mode, (_, _, height) in MODES.items():
        for survivor in "JKL":
            p = root / (mode + "_" + survivor)
            seed(p, rows)
            with (
                closing(db(p, "local")) as journal,
                journal,
                closing(db(p, survivor)) as store,
                store,
            ):
                for case, *_ in rows:
                    key = case[0]
                    log = logs[key][:height]
                    journal.execute(
                        "UPDATE journals SET entries=? WHERE k=? AND slot='Y'",
                        (json.dumps(log), key),
                    )
                    store.execute(
                        "UPDATE marks SET inc=?,n=?,head=? WHERE k=? AND slot='Y'",
                        (*mark(case, "Y", INC, log), key),
                    )
            with closing(sqlite3.connect(p / "archive.sqlite")) as c, c:
                c.execute(
                    "CREATE TABLE receipts(k TEXT,slot TEXT,inc TEXT,n INTEGER,head TEXT)"
                )
                for case, *_ in rows:
                    for i in range(1, height + 1):
                        c.execute(
                            "INSERT INTO receipts VALUES (?,'Y',?,?,?)",
                            (case[0], *mark(case, "Y", INC, logs[case[0]][:i])),
                        )


def run(root, phase):
    rows = cases()
    if phase == "stage":
        return stage(root, rows)
    require(phase == "recover")
    floors = {
        "old": PRIOR / "older.sqlite",
        "current": PRIOR / "persist/floor.sqlite",
        "empty": root / "no_floor.sqlite",
        "second": root / "second/floor.sqlite",
    }
    with (root / "results.csv").open("x", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            ["mode", "survivor", "key", "offered", "status", "writes", "readback"]
        )
        for mode, (floor, archive, height) in MODES.items():
            for n in "JKL":
                p = root / (mode + "_" + n)
                for case, *_ in rows:
                    log = history(p, case[0], "Y", INC)
                    require(len(log) == height)
                    status = recover(
                        floors[floor],
                        root / (archive + ".sqlite"),
                        p,
                        case,
                        "Y",
                        INC,
                        log,
                    )
                    writes = 0
                    for node in "JKL":
                        with closing(db(p, node)) as c:
                            writes += c.execute(
                                "SELECT count(*) FROM transitions WHERE k=?", (case[0],)
                            ).fetchone()[0]
                    check = vote(
                        p, dict.fromkeys("JKL", p), case, "Y", INC, log[-1], atomic=True
                    )
                    out.writerow([mode, n, case[0], height, status, writes, check])


if __name__ == "__main__":
    run(Path(sys.argv[2]), sys.argv[1])
