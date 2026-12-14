"""Stage decisions and reopen in another process for replay across restored images."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier
from pathlib import Path
import csv
import json
import sys

from evaluation import grant_witness as w
from evaluation import recovery_epoch as local
from evaluation.archive_floor import create, publish
from evaluation.corroborated_study import cases
from evaluation.delivery_receipt import readonly, retain
from evaluation.evidence import require
from evaluation.freshness_study import INC
from evaluation.retained_finalisation_study import FLOOR, PRIOR, SOURCE

MODES = (
    "cancel_image",
    "final_image",
    "opposed",
    "duplicates",
    "cancel_cut",
    "decision_cut",
    "effect_cut",
    "cancel_ack",
    "final_ack",
    "outage",
    "witness_rollback",
    "joint_cancel",
    "joint_final",
)
IMAGES = (
    "cancel_image",
    "final_image",
    "opposed",
    "duplicates",
    "witness_rollback",
    "joint_cancel",
    "joint_final",
)


def prepare(p, rows, logs, mode):
    slots = "XY" if mode == "cancel_image" else "Y"
    identities = [(case[0], s, INC) for case, *_ in rows for s in slots]
    local.init(p, identities)
    path = p / "witness.sqlite"
    w.init(path, identities)
    for case, *_ in rows:
        log = logs[case[0]]
        require(
            retain(
                p / "archive.sqlite", PRIOR / "second/receiver.sqlite", case, "Y", INC
            )
            == "retained"
        )
        require(
            w.issue(path, p, FLOOR, case, "Y", INC, log, 0, "original") == "prepared"
        )
        if slots == "XY":
            require(
                w.issue(
                    path, p, p.parent / "other.sqlite", case, "X", INC, log, 0, "other"
                )
                == "prepared"
            )


def stage(p, mode, args, pool, i):
    path = p / "witness.sqlite"
    if mode in ("opposed", "duplicates"):
        gate = Barrier(2, timeout=15)

        def race(image):
            gate.wait()
            return w.decide(
                path,
                p / "image" if image else p,
                FLOOR,
                *args,
                cancel=mode == "opposed" and image,
            )

        order = [False, True] if i % 2 == 0 else [True, False]
        return dict(zip(order, pool.map(race, order)))
    if mode == "outage":
        path = p / "unavailable.sqlite"
    cut = {
        "cancel_cut": "decision",
        "decision_cut": "decision",
        "effect_cut": "effect",
        "cancel_ack": "ack",
        "final_ack": "ack",
    }.get(mode)
    cancel = mode.startswith("cancel") or mode in ("witness_rollback", "joint_cancel")
    return {False: w.decide(path, p, FLOOR, *args, cancel=cancel, cut=cut), True: "-"}


def resume(p, mode, args):
    path = p / "witness.sqlite"
    probe = unrelated = "-"
    if mode in IMAGES:
        alternate = p / "image"
        if mode.startswith("joint") or mode == "witness_rollback":
            path = alternate / "witness.sqlite"
        if mode == "witness_rollback":
            alternate = p
        probe = w.decide(path, alternate, FLOOR, *args)
    if mode == "cancel_image":
        unrelated = w.decide(
            path, p, p.parent / "other.sqlite", args[0], "X", INC, args[3], 0, "other"
        )
    cancel = mode.startswith("cancel") or mode in ("witness_rollback", "joint_cancel")
    replay = w.decide(p / "witness.sqlite", p, FLOOR, *args, cancel=cancel)
    return [probe, replay, unrelated]


def run(root, phase):
    rows = cases()
    start = phase == "stage"
    require(start or phase == "recover")
    with closing(readonly(SOURCE / "sender.sqlite")) as c:
        logs = {
            k: json.loads(log)
            for k, log in c.execute("SELECT k,entries FROM pending WHERE done=1")
        }
    if start:
        create(root / "other.sqlite")
        for case, *_ in rows:
            require(
                publish(root / "other.sqlite", case, "X", INC, logs[case[0]])
                == "published"
            )
    with (
        (root / (phase + ".csv")).open("x", newline="") as f,
        ThreadPoolExecutor(2) as pool,
    ):
        out = csv.writer(f)
        out.writerow(
            ["mode", "key"]
            + (["primary", "alternate"] if start else ["probe", "replay", "unrelated"])
        )
        for mode in MODES:
            p = root / mode
            if start:
                prepare(p, rows, logs, mode)
                if mode in IMAGES:
                    prepare(p / "image", rows, logs, "image")
            for i, (case, *_) in enumerate(rows):
                key = case[0]
                args = (case, "Y", INC, logs[key], 0, "original")
                if start:
                    status = stage(p, mode, args, pool, i)
                    out.writerow([mode, key, status[False], status[True]])
                else:
                    out.writerow([mode, key, *resume(p, mode, args)])


if __name__ == "__main__":
    run(Path(sys.argv[2]), sys.argv[1])
