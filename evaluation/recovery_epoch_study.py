"""Reopen fenced grant ledgers and replay delayed operations."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
import json
from pathlib import Path
import sqlite3
import sys
from threading import Barrier

from evaluation.corroborated_study import cases
from evaluation.delivery_receipt import readonly, retain
from evaluation.evidence import require
from evaluation.freshness import mark, db
from evaluation.freshness_study import INC, seed
from evaluation.retained_finalisation_study import FLOOR, OLD, SOURCE, PRIOR
from evaluation.recovery_epoch import init, authorise, finish, advance, restore

MODES = (
    "late",
    "renew",
    "cancel",
    "complete",
    "after_repair",
    "second",
    "race",
    "rollback",
)


def fixture(p, rows, logs, height):
    seed(p, rows)
    with (
        closing(db(p, "local")) as local,
        local,
        closing(db(p, "J")) as store,
        store,
        closing(sqlite3.connect(p / "archive.sqlite")) as archive,
        archive,
    ):
        archive.execute("CREATE TABLE receipts(k,slot,inc,n,head)")
        for case, *_ in rows:
            k = case[0]
            log = logs[k][:height]
            local.execute(
                "UPDATE journals SET entries=? WHERE k=? AND slot='Y'",
                (json.dumps(log), k),
            )
            store.execute(
                "UPDATE marks SET inc=?,n=?,head=? WHERE k=? AND slot='Y'",
                (*mark(case, "Y", INC, log), k),
            )
            for i in range(1, height + 1):
                archive.execute(
                    "INSERT INTO receipts VALUES(?,'Y',?,?,?)",
                    (k, *mark(case, "Y", INC, log[:i])),
                )


def prepare(p, rows, logs, mode):
    init(p, [(case[0], "Y", INC) for case, *_ in rows])
    fixture(p / "two", rows, logs, 2)
    if mode in ("complete", "race"):
        fixture(p / "three", rows, logs, 3)
    for case, *_ in rows:
        args = (case, "Y", INC, logs[case[0]])
        require(
            retain(p / "archive.sqlite", PRIOR / "second/receiver.sqlite", *args[:3])
            == "retained"
        )
        require(authorise(p, FLOOR, *args, 0, "original") == "prepared")


def stage(p, mode, args, pool):
    case, slot, inc, log = args
    identity = (case[0], slot, inc)
    first = "pending"
    if mode == "cancel":
        first = finish(p, FLOOR, *args, 0, "original", cancel=True)
    if mode == "complete":
        first = finish(p, FLOOR, *args, 0, "original")
    if mode == "race":
        gate = Barrier(2, timeout=15)

        def compete(action):
            gate.wait()
            if action == "recovery":
                return advance(p, identity, 0)
            return finish(p, FLOOR, *args, 0, "original")

        first, fence = pool.map(compete, ("finish", "recovery"))
    else:
        fence = advance(p, identity, 0)
    require(fence == "fenced")
    require(authorise(p, FLOOR, *args, 1, "premature") == "stale")
    held = finish(p, FLOOR, *args, 0, "original")
    require(held == ("retry" if first == "finalised" else "stale"))
    if mode == "after_repair":
        require(
            restore(p, p / "two", OLD, case, slot, inc, log[:2], 1, cut=True)
            == "interrupted"
        )
    return [first, fence, held]


def resume(p, mode, args):
    case, slot, inc, log = args
    identity = (case[0], slot, inc)
    repaired = restore(p, p / "two", OLD, case, slot, inc, log[:2], 1)
    if repaired == "receiver_position":
        require(restore(p, p / "three", FLOOR, *args, 1) == "repaired")
    else:
        require(repaired in ("repaired", "retry"))
    require(advance(p, identity, 0) == "stale")
    late = finish(p, FLOOR, *args, 0, "original")
    issued = again = final = ""
    if mode in ("renew", "cancel", "second"):
        require(authorise(p, OLD, *args, 1, "fresh") == "fenced")
        require(authorise(p, FLOOR, *args, 1, "original") == "blocked")
        issued = authorise(p, FLOOR, *args, 1, "fresh")
        again = finish(p, FLOOR, *args, 0, "original")
        if mode == "second":
            require(advance(p, identity, 1) == "fenced")
            require(restore(p, p / "two", OLD, case, slot, inc, log[:2], 2) == "retry")
        final = finish(p, FLOOR, *args, 1, "fresh")
    if mode == "rollback":
        # Alternate pre-fence snapshot, with a matching empty receiver.
        final = finish(p.parent / "prior_image", FLOOR, *args, 0, "original")
    return [repaired, late, issued, again, final]


def run(root, phase):
    rows = cases()
    with closing(readonly(SOURCE / "sender.sqlite")) as c:
        logs = {
            k: json.loads(raw)
            for k, raw in c.execute("SELECT k,entries FROM pending WHERE done=1")
        }
    start = phase == "stage"
    require(start or phase == "recover")
    if start:
        prepare(root / "prior_image", rows, logs, "prior")
    with (
        (root / (phase + ".csv")).open("x", newline="") as f,
        ThreadPoolExecutor(2) as pool,
    ):
        out = csv.writer(f)
        out.writerow(
            ["mode", "key"]
            + (
                ["first", "fence", "held"]
                if start
                else ["restore_two", "late", "issued", "after_renewal", "final_attempt"]
            )
        )
        for mode in MODES:
            p = root / mode
            if start:
                prepare(p, rows, logs, mode)
            for case, *_ in rows:
                args = (case, "Y", INC, logs[case[0]])
                result = stage(p, mode, args, pool) if start else resume(p, mode, args)
                out.writerow([mode, case[0], *result])


if __name__ == "__main__":
    run(Path(sys.argv[2]), sys.argv[1])
