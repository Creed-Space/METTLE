"""Stage witness faults, reopen, replay delayed tickets and resume valid work."""

from contextlib import closing
import csv
import json
from pathlib import Path
import sys

from evaluation import epoch_witness as w
from evaluation import recovery_epoch as local
from evaluation.corroborated_study import cases
from evaluation.delivery_receipt import readonly
from evaluation.evidence import require
from evaluation.freshness_study import INC
from evaluation.recovery_epoch_study import prepare
from evaluation.retained_finalisation_study import FLOOR, OLD, SOURCE

MODES = (
    "rollback",
    "published",
    "uncommitted",
    "fenced",
    "missing",
    "outage",
    "old_view",
    "issue_outage",
    "finish_outage",
    "second",
    "complete",
    "joint",
    "local_first",
    "cancel_image",
)
IMAGES = ("rollback", "joint", "local_first", "cancel_image")


def stage(root, p, mode, args):
    path = p / "witness.sqlite"
    identity = (args[0][0], *args[1:3])
    if mode == "cancel_image":
        return w.finish(path, p, FLOOR, *args, 0, "original", cancel=True)
    if mode == "complete":
        require(w.finish(path, p, FLOOR, *args, 0, "original") == "finalised")
    if mode == "local_first":
        return local.advance(p, identity, 0)
    return w.advance(path, p, identity, 0, cut=mode)


def resume(root, p, mode, args):
    case, slot, inc, log = args
    identity = (case[0], slot, inc)
    path = p / "witness.sqlite"
    old = root / "old.sqlite"
    offline = root / "absent.sqlite"
    test = "-"
    if mode == "cancel_image":
        require(w.finish(path, p, FLOOR, *args, 0, "original") == "stale")
        return [
            "-",
            "-",
            w.finish(path, p / "image", FLOOR, *args, 0, "original"),
            "-",
            "-",
        ]
    if mode in ("uncommitted", "published"):
        if mode == "published":
            test = w.finish(path, p, FLOOR, *args, 0, "original")
            require(test == "mismatch")
        require(w.advance(path, p, identity, 0) == "fenced")

    def restore(source):
        return w.restore(source, p, p / "two", OLD, case, slot, inc, log[:2], 1)

    if mode in ("missing", "outage", "old_view", "local_first"):
        wrong = {
            "missing": root / "empty.sqlite",
            "outage": offline,
            "old_view": old,
            "local_first": path,
        }[mode]
        test = restore(wrong)
        require(test in ("missing", "unavailable", "mismatch"))
        if mode == "local_first":
            return [
                test,
                "-",
                w.finish(path, p / "image", FLOOR, *args, 0, "original"),
                "-",
                "-",
            ]
    reopened = restore(path)
    if mode == "complete":
        require(reopened == "receiver_position")
        require(w.restore(path, p, p / "three", FLOOR, *args, 1) == "repaired")
        return [
            test,
            reopened,
            w.finish(path, p, FLOOR, *args, 0, "original"),
            "-",
            "-",
        ]
    require(reopened == "repaired")
    probe = p / "image" if mode in IMAGES else p
    late = w.finish(
        old if mode == "joint" else path, probe, FLOOR, *args, 0, "original"
    )
    if mode == "issue_outage":
        test = w.authorise(offline, p, FLOOR, *args, 1, "fresh")
        require(test == "unavailable")
    grant = w.authorise(path, p, FLOOR, *args, 1, "fresh")
    require(grant == "prepared")
    if mode in ("finish_outage", "old_view"):
        test = w.finish(
            offline if mode == "finish_outage" else old, p, FLOOR, *args, 1, "fresh"
        )
        require(test in ("unavailable", "mismatch"))
    if mode == "second":
        require(w.advance(path, p, identity, 1) == "fenced")
        require(
            w.restore(path, p, p / "two", OLD, case, slot, inc, log[:2], 2) == "retry"
        )
        require(w.finish(path, p, FLOOR, *args, 1, "fresh") == "stale")
        require(w.authorise(path, p, FLOOR, *args, 2, "newer") == "prepared")
        final = w.finish(path, p, FLOOR, *args, 2, "newer")
    else:
        final = w.finish(path, p, FLOOR, *args, 1, "fresh")
    return [test, reopened, late, grant, final]


def run(root, phase):
    rows = cases()
    identities = [(r[0][0], "Y", INC) for r in rows]
    with closing(readonly(SOURCE / "sender.sqlite")) as c:
        logs = {
            k: json.loads(raw)
            for k, raw in c.execute("SELECT k,entries FROM pending WHERE done=1")
        }
    start = phase == "stage"
    require(start or phase == "recover")
    if start:
        w.init(root / "old.sqlite", identities)
        w.init(root / "empty.sqlite", [])
    with (root / (phase + ".csv")).open("x", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            ["mode", "key"]
            + (
                ["status", "epoch", "phase"]
                if start
                else ["fault_probe", "restore_two", "late", "grant", "final"]
            )
        )
        for mode in MODES:
            p = root / mode
            if start:
                prepare(p, rows, logs, mode)
                w.init(p / "witness.sqlite", identities)
                if mode in IMAGES:
                    prepare(p / "image", rows, logs, "prior")
            for case, *_ in rows:
                k = case[0]
                args = (case, "Y", INC, logs[k])
                if start:
                    result = [stage(root, p, mode, args), *w.state(p, (k, "Y", INC))]
                else:
                    result = resume(root, p, mode, args)
                out.writerow([mode, k, *result])


if __name__ == "__main__":
    run(Path(sys.argv[2]), sys.argv[1])
