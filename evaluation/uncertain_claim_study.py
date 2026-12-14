"""Pair old uncertain inputs with different execution histories and evidence faults."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier
import csv
import json
from pathlib import Path
import sys

from evaluation.corroborated_study import cases
from evaluation.decision_checkpoint import enrol, decide
from evaluation.delivery_receipt import readonly
from evaluation.evidence import require
from evaluation.freshness_study import INC
from evaluation.grant_witness_study import prepare
from evaluation.retained_finalisation_study import FLOOR, SOURCE
from evaluation.uncertain_claim import binding, init, resolve, transition

PRIOR = Path("output/suite13-decision-checkpoint-20261214")
MODES = (
    "before",
    "after",
    "effect_cut",
    "fence_cut",
    "fenced",
    "assigned",
    "race",
    "outage",
    "no_enrolment",
    "lost_outcome",
    "old_authority",
    "joint",
)
EXECUTED = ("after", "lost_outcome", "old_authority", "joint")


def setup(root, mode, action, rows, logs):
    root.mkdir()
    with closing(
        readonly(PRIOR / ("early_claim_" + action) / "checkpoint.sqlite")
    ) as c:
        claims = c.execute(
            "SELECT k,slot,inc,n,head,epoch,ticket,claim FROM checkpoints WHERE confirmed=0"
        ).fetchall()
    require(len(claims) == 12)
    init(root, claims if mode != "no_enrolment" else [])
    if mode in ("lost_outcome", "old_authority", "joint"):
        (root / "old").mkdir()
        init(root / "old", claims)
    for branch in ("primary", "restored"):
        p = root / branch
        prepare(p, rows, logs, "normal")
        path = p / "checkpoint.sqlite"
        enrol(path, p)
        for case, *_ in rows:
            args = (case, "Y", INC, logs[case[0]], 0, "original")
            require(
                binding(*args, "cancelled" if action == "cancel" else "final") in claims
            )
            require(
                decide(path, p, FLOOR, *args, cancel=action == "cancel", cut="claim")
                == "claim_only"
            )


def stage(root, mode, args):
    def step(op, cut=None):
        return transition(root, root / "primary", FLOOR, args, op, cut=cut)

    if mode in EXECUTED:
        return step("execute")
    if mode == "effect_cut":
        return step("execute", "effect")
    if mode == "fence_cut":
        return step("fence", "fence")
    if mode in ("fenced", "assigned"):
        require(step("fence") == "proved")
        return "proved" if mode == "fenced" else step("assign")
    return "uncertain"


def replay(root, mode, args, pool, i):
    p = root / "restored"
    authority = root / "old" if mode in ("old_authority", "joint") else root

    def old():
        return transition(authority, root / "primary", FLOOR, args, "execute", 0)

    def recover():
        return resolve(authority, p, FLOOR, args)

    probe = "-"
    if mode in ("outage", "lost_outcome", "old_authority"):
        evidence = {
            "outage": root / "absent.sqlite",
            "lost_outcome": root / "old/outcomes.sqlite",
            "old_authority": root / "outcomes.sqlite",
        }[mode]
        probe = transition(authority, p, FLOOR, args, "fence", outcomes=evidence)
        require(probe == ("unavailable" if mode == "outage" else "inconsistent"))
        if mode != "outage":
            return probe, "held", "-", "-"
    if mode == "race":
        gate = Barrier(2, timeout=15)

        def compete(fn):
            gate.wait()
            return fn()

        order = [recover, old] if i % 2 else [old, recover]
        results = dict(zip(order, pool.map(compete, order)))
        status, late = results[recover], results[old]
    else:
        status = recover()
        late = old()
    return probe, status, late, recover()


def run(folder, phase):
    rows = cases()
    with (PRIOR / "recover.csv").open() as f:
        prior = {
            (r["key"], r["action"])
            for r in csv.DictReader(f)
            if r["mode"] == "claim" and r["second_retry"] == "uncertain"
        }
    require(prior == {(row[0][0], a) for row in rows for a in ("cancel", "final")})
    with closing(readonly(SOURCE / "sender.sqlite")) as c:
        logs = {
            k: json.loads(raw)
            for k, raw in c.execute("SELECT k,entries FROM pending WHERE done=1")
        }
    start = phase == "stage"
    require(start or phase == "recover")
    with (
        (folder / (phase + ".csv")).open("x", newline="") as f,
        ThreadPoolExecutor(2) as pool,
    ):
        out = csv.writer(f)
        out.writerow(
            ["mode", "action", "key"]
            + (["initial"] if start else ["probe", "resolution", "original", "retry"])
        )
        for mode in MODES:
            for action in ("cancel", "final"):
                root = folder / (mode + "_" + action)
                if start:
                    setup(root, mode, action, rows, logs)
                for i, (case, *_) in enumerate(rows):
                    k = case[0]
                    args = (
                        case,
                        "Y",
                        INC,
                        logs[k],
                        0,
                        "original",
                        "cancelled" if action == "cancel" else "final",
                    )
                    result = (
                        [stage(root, mode, args)]
                        if start
                        else replay(root, mode, args, pool, i)
                    )
                    out.writerow([mode, action, k, *result])


if __name__ == "__main__":
    run(Path(sys.argv[2]), sys.argv[1])
