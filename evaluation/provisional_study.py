"""Replay prior schedules. Suppress individual protocol steps to model partitions."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
import hashlib
from pathlib import Path
import sqlite3
import sys
from threading import Barrier

from evaluation.admission import SINK, WITNESS, cancel
from evaluation.admission_study import evidence
from evaluation.evidence import require
from evaluation.provisional import SENDER, RECEIVER, prepare, lookup, finalise, settle
from evaluation.sender_outbox import SCHEMA, connect, drain, enqueue, seal

PRIOR = Path("output/suite13-commitment-20261214/stage.csv")
SHA = "45ff167b185b1f3f0a211e1fa6b4b771607c19cd2e384d4cab93947dabb0f8b8"
# P prepare, F finalise, A apply, W withdraw, N notify, L reload receipt.
FAULTS = {
    "lost_prepare_reply": ("P", "LFAA"),
    "before_final": ("PA", "LFA"),
    "before_final_withdraw": ("PWA", "LFAN"),
    "lost_commit_reply": ("PF", "LFAA"),
    "lost_abort_reply": ("PWF", "LFAA"),
    "withdraw_after_final": ("PFW", "LFAN"),
    "notice_before_recovery": ("PFWN", "LFAA"),
    "lost_effect_ack": ("PFA", "LFAA"),
    "permanent_before": ("PA", "LA"),
    "permanent_after": ("PF", "LA"),
    "missing_ack": ("PFA", "LFA"),
    "duplicate": ("PPFFAA", "PLFA"),
    "false_grant": ("PFA", "LFA"),
    "bad_receipt": ("PBA", "LFA"),
}


def cases():
    require(hashlib.sha256(PRIOR.read_bytes()).hexdigest() == SHA)
    with PRIOR.open() as f:
        for r in csv.DictReader(f):
            if r["kind"] == "order" and r["batch"].endswith(":once"):
                yield (
                    r["batch"],
                    r["mode"],
                    "order",
                    r["sequence"].translate(str.maketrans("RDE", "PFA")),
                    "",
                )
    for mode in ("direct", "choice"):
        for kind, (first, second) in FAULTS.items():
            yield mode + kind, mode, kind, first, second
        for kind, steps in [
            ("sender_race", "PXA"),
            ("receiver_race", "PFWY"),
            ("apply_retry", "PFZ"),
            ("final_retry", "PTA"),
        ]:
            for i in range(10):
                yield mode + kind + str(i), mode, kind, steps, "LFA"


def init(folder):
    for name, schema in (
        ("sender", SCHEMA + SENDER),
        ("sink", SINK + RECEIVER),
        ("witness", WITNESS),
    ):
        with closing(sqlite3.connect(folder / (name + ".sqlite"))) as db:
            db.executescript(schema)
    lost = set()
    with closing(connect(folder, "sender")) as db:
        for key, mode, kind, _, _ in cases():
            token, _ = evidence(key, mode)
            enqueue(db, key, token)
            seal(db, key)
            if kind == "missing_ack":
                lost.add((key, "grant", "sink"))
    drain(folder, lost=lost)


def run(folder, phase):
    if phase == "stage":
        init(folder)
    with (
        (folder / (phase + ".csv")).open("x", newline="") as f,
        ThreadPoolExecutor(3) as pool,
    ):
        writer = csv.writer(f)
        writer.writerow(
            [
                "batch",
                "mode",
                "kind",
                "sequence",
                "trace",
                "draft",
                "decision",
                "resolution",
            ]
        )
        for key, mode, kind, first, second in cases():
            token, _ = evidence(key, mode)
            args = (key, token, "review-1")
            receipt = reply = None

            def call(op):
                with closing(
                    connect(folder, "sender" if op in "FWB" else "sink")
                ) as db:
                    if op == "P":
                        return prepare(db, *args)
                    if op == "L":
                        row = db.execute(
                            "SELECT receipt FROM resolved WHERE batch=?", (key,)
                        ).fetchone()
                        return row[0] if row else lookup(db, *args)
                    if op in "FB":
                        return finalise(db, *args, receipt if op == "F" else "wrong")
                    if op == "A":
                        return settle(db, *args, reply)
                    if op == "W":
                        return enqueue(db, key)
                    if op == "N":
                        cancel(db, key)
                        return "notice"
                    raise ValueError(op)

            steps = first if phase == "stage" else second
            trace = []
            for op in steps:
                if op in "XYZT":
                    ops = {"X": "FW", "Y": "AN", "Z": "AAA", "T": "FFF"}[op]
                    barrier = Barrier(len(ops), timeout=15)

                    def worker(c):
                        barrier.wait()
                        return call(c)

                    results = list(pool.map(worker, ops))
                else:
                    ops = op
                    results = [call(op)]
                for c, v in zip(ops, results, strict=True):
                    if c in "PL":
                        receipt = v
                        v = "bound" if v else "held"
                    if c in "FB":
                        reply = v
                        v = v[1] if v else "held"
                    trace.append(v)
            with (
                closing(connect(folder, "sender")) as s,
                closing(connect(folder, "sink")) as d,
            ):
                draft = d.execute(
                    "SELECT count(*) FROM drafts WHERE batch=?", (key,)
                ).fetchone()[0]
                decision = s.execute(
                    "SELECT outcome FROM decisions WHERE batch=?", (key,)
                ).fetchone()
                resolved = d.execute(
                    "SELECT status FROM resolved WHERE batch=?", (key,)
                ).fetchone()
                writer.writerow(
                    [
                        key,
                        mode,
                        kind,
                        steps,
                        " ".join(trace),
                        draft,
                        decision[0] if decision else "",
                        resolved[0] if resolved else "",
                    ]
                )


if __name__ == "__main__":
    require(sys.argv[1] in ("stage", "recover"))
    run(Path(sys.argv[2]), sys.argv[1])
