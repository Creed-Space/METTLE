"""Compare local approval with split and atomic validation under paired schedules."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
import hashlib
from pathlib import Path
import sqlite3
import sys
from threading import Barrier

from evaluation.admission_study import evidence
from evaluation.evidence import require
from evaluation.revocable import (
    LEDGER,
    CACHE,
    control,
    publish,
    read,
    refresh,
    use,
    valid,
)
from evaluation.sender_outbox import connect

PRIOR = Path("output/suite13-provisional-20261214/stage.csv")
SHA = "f2b28569a4bea12d980973a0e9d48fc707e85e7d5ed2689eb5d27a128537caa9"
ARMS = ("cached", "split", "atomic")
# V fetch, C validate, U use, W withdraw, N notify, D disconnect, R replace.
FAULTS = {
    "stale": "VWCU",
    "withdraw_gap": "VCWU",
    "revision_gap": "VCRU",
    "stale_revision": "VRCU",
    "fresh": "VCRVCU",
    "reordered": "VWNOCU",
    "offline": "VDCU",
    "drop_after_check": "VCDU",
    "offline_withdraw": "VCDWU",
    "restart_stale": "VCW",
    "restart_valid": "VC",
    "lost_reply": "VCU",
    "late_retry": "VCUW",
    "false_grant": "VCU",
    "two_uses": "VCUCJ",
    "later_revocation": "VCUWCJ",
}


def cases():
    require(hashlib.sha256(PRIOR.read_bytes()).hexdigest() == SHA)
    with PRIOR.open() as stream:
        for r in csv.DictReader(stream):
            if r["kind"] == "order":
                yield (
                    r["batch"],
                    r["mode"],
                    "order",
                    r["sequence"].translate(str.maketrans("PFA", "VCU")),
                    "",
                )
    for mode in ("direct", "choice"):
        for kind, seq in FAULTS.items():
            post = {
                "offline": "CU",
                "drop_after_check": "CU",
                "offline_withdraw": "CU",
                "restart_stale": "UCU",
                "restart_valid": "UCU",
                "lost_reply": "CU",
                "late_retry": "CU",
                "revision_gap": "VCU",
                "stale_revision": "VCU",
            }.get(kind, "")
            yield mode + kind, mode, kind, seq, post
        for kind, seq in (
            ("withdraw_race", "VCX"),
            ("revision_race", "VCY"),
            ("retry_race", "VCZ"),
        ):
            for n in range(10):
                yield f"{mode}_{kind}_{n}", mode, kind, seq, ""


def run(folder, phase):
    if phase == "stage":
        for name, schema in (("sender", LEDGER), ("views", CACHE)):
            with closing(sqlite3.connect(folder / (name + ".sqlite"))) as db:
                db.executescript(schema)
    with (
        (folder / (phase + ".csv")).open("x", newline="") as f,
        ThreadPoolExecutor(3) as pool,
    ):
        out = csv.writer(f)
        out.writerow(["case", "arm", "mode", "kind", "sequence", "trace", "uses"])
        for case, mode, kind, first, second in cases():
            token, _ = evidence(case, mode)
            for arm in ARMS:
                key = case + "/" + arm
                connected = True
                checked = original = None
                if phase == "stage":
                    with closing(connect(folder, "sender")) as db:
                        original = publish(db, key, token)

                def act(op):
                    nonlocal checked, connected
                    if op == "D":
                        connected = False
                        return "offline"
                    if op in "WR":
                        with closing(connect(folder, "sender")) as db:
                            return publish(db, key, token if op == "R" else None).state
                    with closing(connect(folder, "views")) as receiver:
                        if op == "O":
                            return (
                                "accepted" if refresh(receiver, original) else "ignored"
                            )
                        if op in "VN":
                            if not connected:
                                return "offline"
                            with closing(connect(folder, "sender")) as db:
                                new = read(db, key)
                            return "updated" if refresh(receiver, new) else "ignored"
                        view = read(receiver, key, True)
                        if op == "C":
                            checked = None
                            if arm == "cached":
                                return "cached"
                            if not connected:
                                return "offline"
                            with closing(connect(folder, "sender")) as db:
                                if valid(db, view):
                                    checked = view
                            return "valid" if checked else "invalid"
                        require(op in ("U", "J"))
                        req = "use-1" if op == "U" else "use-2"
                        if arm == "atomic":
                            if not connected:
                                return "offline"
                            with closing(connect(folder, "sender")) as db:
                                return use(db, key, view, req)
                        if arm == "split" and (checked is None or checked != view):
                            return "held"
                        return control(receiver, view, req)

                steps = first if phase == "stage" else second
                trace = []
                for op in steps:
                    if op in "XYZ":
                        ops = {"X": "WU", "Y": "RU", "Z": "UUU"}[op]
                        gate = Barrier(len(ops), timeout=15)

                        def worker(c):
                            gate.wait()
                            return act(c)

                        trace.extend(pool.map(worker, ops))
                    else:
                        trace.append(act(op))
                sender = arm == "atomic"
                with closing(connect(folder, "sender" if sender else "views")) as db:
                    sql = (
                        "SELECT count(*) FROM ledger WHERE op='use' AND k=?"
                        if sender
                        else "SELECT count(*) FROM local_uses WHERE k=?"
                    )
                    out.writerow(
                        [
                            case,
                            arm,
                            mode,
                            kind,
                            steps,
                            " ".join(trace),
                            db.execute(sql, (key,)).fetchone()[0],
                        ]
                    )


if __name__ == "__main__":
    require(sys.argv[1] in ("stage", "recover"))
    run(Path(sys.argv[2]), sys.argv[1])
