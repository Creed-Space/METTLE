"""Paired original-versus-successor schedules with independent evidence images."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier
import csv
import json
from pathlib import Path
import sys

from evaluation.corroborated_study import cases
from evaluation.delivery_receipt import readonly
from evaluation.evidence import require
from evaluation.freshness_study import INC
from evaluation.retained_finalisation_study import FLOOR, SOURCE
from evaluation.uncertain_claim_study import setup
from evaluation.revocation_generation import enrol, resolve, transition

PRIOR = Path("output/suite13-uncertain-claims-20261214")
MODES = (
    "old_authority",
    "old_evidence",
    "between",
    "before_commit",
    "outage",
    "after",
    "race",
    "effect_cut",
    "joint",
    "done_old_authority",
    "done_old_evidence",
    "done_joint",
)


def assign(root, p, args):
    for op, expected in (
        ("fence", "published"),
        ("fence", "proved"),
        ("assign", "assigned"),
    ):
        require(transition(root, p, FLOOR, args, op) == expected)


def stage(root, mode, args):
    p = root / "restored"
    if mode == "between":
        return transition(root, p, FLOOR, args, "fence")
    if mode == "before_commit":
        return transition(root, p, FLOOR, args, "fence", cut="before_commit")
    if mode == "after":
        return transition(root, root / "primary", FLOOR, args, "execute")
    if mode == "race":
        return "open"
    assign(root, p, args)
    if mode.startswith("done_"):
        # Independently built pre-effect snapshot at the same generation.
        assign(root / "old", p, args)
        return transition(root, root / "primary", FLOOR, args, "execute", 1)
    if mode == "effect_cut":
        return transition(root, p, FLOOR, args, "execute", 1, cut="effect")
    return "assigned"


def replay(root, mode, args, pool, i):
    old = root / "old"
    p = root / "restored"
    q = root / "primary"
    probes = ["-"] * 3
    if mode == "race":
        gate = Barrier(2, timeout=15)

        def race(role):
            gate.wait()
            if role == "original":
                return transition(root, q, FLOOR, args, "execute")
            return resolve(root, p, FLOOR, args)

        roles = ["original", "resolver"]
        if i % 2:
            roles.reverse()
        statuses = dict(zip(roles, pool.map(race, roles)))
        return [
            statuses["original"],
            "-",
            "-",
            statuses["resolver"],
            transition(root, q, FLOOR, args, "execute"),
            resolve(root, p, FLOOR, args),
        ]
    if mode in (
        "old_authority",
        "old_evidence",
        "between",
        "outage",
        "done_old_authority",
        "done_old_evidence",
    ):
        auth = old if mode.endswith("old_authority") else root
        evidence = (old if mode.endswith("old_evidence") else root) / "outcomes.sqlite"
        if mode == "outage":
            evidence = root / "missing.sqlite"
        probes = [
            transition(auth, folder, FLOOR, args, op, attempt, evidence=evidence)
            for folder, op, attempt in (
                (q, "execute", 0),
                (p, "assign", 1),
                (p, "execute", 1),
            )
        ]
    if mode == "joint":
        probes[0] = transition(old, q, FLOOR, args, "execute")
    if mode == "done_joint":
        probes[2] = transition(old, p, FLOOR, args, "execute", 1)
    result = resolve(root, p, FLOOR, args)
    late = transition(root, q, FLOOR, args, "execute")
    return [*probes, result, late, resolve(root, p, FLOOR, args)]


def run(folder, phase):
    rows = cases()
    with (PRIOR / "late.csv").open() as f:
        failed = {
            (r["key"], r["action"])
            for r in csv.DictReader(f)
            if r["original_via_old_authority"] == "executed"
        }
    require(failed == {(r[0][0], a) for a in ("cancel", "final") for r in rows})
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
            + (
                ["initial"]
                if start
                else [
                    "original_probe",
                    "assign_probe",
                    "replacement_probe",
                    "resolution",
                    "late",
                    "retry",
                ]
            )
        )
        for mode in MODES:
            for action in ("cancel", "final"):
                root = folder / (mode + "_" + action)
                if start:
                    setup(root, "old_authority", action, rows, logs)
                    enrol(root)
                    enrol(root / "old")
                for i, (case, *_) in enumerate(rows):
                    key = case[0]
                    args = (
                        case,
                        "Y",
                        INC,
                        logs[key],
                        0,
                        "original",
                        "cancelled" if action == "cancel" else "final",
                    )
                    result = (
                        [stage(root, mode, args)]
                        if start
                        else replay(root, mode, args, pool, i)
                    )
                    out.writerow([mode, action, key, *result])


if __name__ == "__main__":
    run(Path(sys.argv[2]), sys.argv[1])
