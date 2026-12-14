"""Reopen separate stores between injected boundaries and receiver retries."""

from concurrent.futures import ThreadPoolExecutor
import csv
from contextlib import closing
import json
from pathlib import Path
import sys
from threading import Barrier

from evaluation.corroborated_study import cases, stage
from evaluation.delivery_receipt import readonly, retain, recover
from evaluation.evidence import require
from evaluation.freshness import history, mark
from evaluation.freshness_study import INC, seed
from evaluation.preflight import vote
from evaluation.retained_finalisation import init, reserve, finish

SOURCE = Path("output/suite13-publication-20261214/persist")
PRIOR = Path("output/suite13-delivery-receipts-20261214")
FLOOR = SOURCE / "floor.sqlite"
OLD = PRIOR / "second/floor.sqlite"
MODES = (
    "clean",
    "before",
    "prepared",
    "proof",
    "effect",
    "ack",
    "outage",
    "cancel",
    "abandon",
    "duplicate",
    "rollback",
)
PROBES = {
    "export_gap": "ack",
    "cancelled": "cancel",
    "abandoned": "abandon",
    "joint_rollback": None,
}


def prepare(root, rows, logs):
    truth = root / "pre_loss"
    seed(truth, rows)
    for case, *_ in rows:
        for entry in logs[case[0]][:2]:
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
        p = root / mode
        init(p)
        for case, *_ in rows:
            require(
                retain(
                    p / "archive.sqlite",
                    PRIOR / "second/receiver.sqlite",
                    case,
                    "Y",
                    INC,
                )
                == "retained"
            )
    for condition in PROBES:
        for survivor in "JKL":
            stage(root / (condition + "_" + survivor), rows, "current_child", survivor)


def inspect(p, k):
    with (
        closing(readonly(p / "archive.sqlite")) as a,
        closing(readonly(p / "receiver.sqlite")) as r,
    ):
        state = a.execute("SELECT state FROM reservations WHERE k=?", (k,)).fetchone()
        proof = a.execute(
            "SELECT head FROM deliveries WHERE k=? AND n=3", (k,)
        ).fetchone()
        effect = r.execute("SELECT head FROM effects WHERE k=?", (k,)).fetchone()
        require(proof == effect and bool(proof) == (state == ("final",)))
        return state[0] if state else "none", int(bool(proof)), int(bool(effect))


def first(p, mode, args):
    if mode == "before":
        return finish(p, FLOOR, *args)
    if mode == "outage":
        return reserve(p / "missing.sqlite", FLOOR, *args)
    require(reserve(p / "archive.sqlite", FLOOR, *args) == "prepared")
    if mode in ("prepared", "abandon", "duplicate"):
        return "prepared"
    return finish(
        p,
        OLD if mode == "rollback" else FLOOR,
        *args,
        cancel=mode == "cancel",
        cut=mode,
    )


def resume(p, mode, args, pool):
    if mode == "abandon":
        return "untouched"
    if mode == "duplicate":
        gate = Barrier(2, timeout=10)

        def attempt(_):
            gate.wait()
            return finish(p, FLOOR, *args)

        return "+".join(sorted(pool.map(attempt, range(2))))
    if mode in ("before", "outage"):
        require(reserve(p / "archive.sqlite", FLOOR, *args) == "prepared")
    return finish(p, FLOOR, *args)


def run(root, phase):
    rows = cases()
    with closing(readonly(SOURCE / "sender.sqlite")) as c:
        logs = {
            k: json.loads(v)
            for k, v in c.execute(
                "SELECT k,entries FROM pending WHERE slot='Y' AND done=1"
            )
        }
    require(phase in ("stage", "recover"))
    if phase == "stage":
        prepare(root, rows, logs)
    with (
        (root / (phase + ".csv")).open("x", newline="") as f,
        ThreadPoolExecutor(2) as pool,
    ):
        out = csv.writer(f)
        out.writerow(["mode", "key", "status", "state", "proof", "effect"])
        for mode in MODES:
            p = root / mode
            for case, *_ in rows:
                k = case[0]
                args = (case, "Y", INC, logs[k])
                require(len(logs[k]) == 3 and mark(*args)[1] == 3)
                if phase == "stage":
                    status = first(p, mode, args)
                else:
                    status = resume(p, mode, args, pool)
                    if mode not in ("cancel", "abandon"):
                        require(finish(p, FLOOR, *args) == "retry")
                out.writerow([mode, k, status, *inspect(p, k)])
    if phase == "recover":
        with (root / "probes.csv").open("x", newline="") as f:
            out = csv.writer(f)
            out.writerow(["condition", "survivor", "key", "status"])
            for condition, mode in PROBES.items():
                archive = (
                    root / mode / "archive.sqlite" if mode else PRIOR / "early.sqlite"
                )
                for survivor in "JKL":
                    folder = root / (condition + "_" + survivor)
                    for case, *_ in rows:
                        entries = history(folder, case[0], "Y", INC)
                        status = recover(OLD, archive, folder, case, "Y", INC, entries)
                        out.writerow([condition, survivor, case[0], status])


if __name__ == "__main__":
    run(Path(sys.argv[2]), sys.argv[1])
