"""Paired fixed schedules, simulated partitions, and concurrent local trials."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
from itertools import permutations
from pathlib import Path
import sqlite3
import sys
from threading import Barrier

from evaluation.admission import SINK, WITNESS, cancel
from evaluation.admission_study import evidence
from evaluation.commitment import SENDER, RECEIVER, authorise, receive, execute
from evaluation.sender_outbox import SCHEMA, connect, drain, enqueue, seal

# R: request, D: deliver last reply, E: execute, W: withdraw, N: veto notice.
# A partition suppresses the relevant operations until the next process.
FAULTS = {
    "request_partition": ("E", "RDEE"),
    "withdraw_under_partition": ("WE", "RDENE"),
    "lost_commit_reply": ("RE", "RDEE"),
    "lost_reply_then_withdraw": ("RWE", "RDENE"),
    "lost_effect_reply": ("RDE", "RDEE"),
    "delivered_then_withdraw": ("RDW", "ENE"),
    "notice_before_retry": ("RDWN", "EE"),
    "duplicate_reply": ("RDD", "EEE"),
    "missing_ack": ("RDE", "RDE"),
    "permanent_partition": ("E", "E"),
    "false_grant": ("RDE", "E"),
    "withdraw_before_commit": ("W", "RDENE"),
}


def trials():
    for mode in ("direct", "choice"):
        for seq in permutations("RDEWN"):
            if seq.index("R") < seq.index("D") < seq.index("E") and seq.index(
                "W"
            ) < seq.index("N"):
                yield mode, "order", "".join(seq), ""
        for name, (pre, post) in FAULTS.items():
            yield mode, name, pre, post
        for _ in range(10):
            yield mode, "sender_race", "SDE", "NE"
            yield mode, "receiver_race", "RDWT", "E"
            yield mode, "retries", "RDU", "E"


def run(folder, phase):
    if phase == "stage":
        for name, schema in (
            ("sender", SCHEMA + SENDER),
            ("sink", SINK + RECEIVER),
            ("witness", WITNESS),
        ):
            with closing(sqlite3.connect(folder / (name + ".sqlite"))) as db:
                db.executescript(schema)
        lost = set()
        with closing(connect(folder, "sender")) as db:
            for i, (mode, kind, _, _) in enumerate(trials()):
                for arm in ("cached", "once"):
                    key = f"{i}:{arm}"
                    token, _ = evidence(str(i), mode)
                    enqueue(db, key, token)
                    seal(db, key)
                    if kind == "missing_ack":
                        lost.add((key, "grant", "witness"))
        drain(folder, lost=lost)

    with (
        (folder / (phase + ".csv")).open("x", newline="") as f,
        ThreadPoolExecutor(3) as pool,
    ):
        writer = csv.writer(f)
        writer.writerow(["batch", "mode", "kind", "sequence", "trace"])
        for i, (mode, kind, pre, post) in enumerate(trials()):
            for arm in ("cached", "once"):
                key = f"{i}:{arm}"
                token, _ = evidence(str(i), mode)
                steps = pre if phase == "stage" else post
                req = "review-1"

                def call(op, proof=None):
                    with closing(
                        connect(folder, "sender" if op in "RW" else "sink")
                    ) as db:
                        if op == "R":
                            return authorise(db, key, token, req)
                        if op == "W":
                            return enqueue(db, key)
                        if op == "D":
                            return receive(db, key, token, req, proof)
                        if op == "N":
                            cancel(db, key)
                            return "notice"
                        if op == "E":
                            return execute(db, key, token, req)
                        raise ValueError(op)

                trace = []
                reply = None
                if phase == "stage" and arm == "cached":
                    trace.append(call("D", call("R")))
                for op in steps:
                    if op in "STU":
                        ops = {"S": "RW", "T": "NE", "U": "EEE"}[op]
                        barrier = Barrier(len(ops), timeout=15)

                        def worker(c):
                            barrier.wait()
                            return call(c) if c != "R" or arm == "once" else None

                        results = list(pool.map(worker, ops))
                        if op == "S":
                            reply = results[0]
                            results[0] = (
                                "cached"
                                if arm == "cached"
                                else "committed"
                                if reply
                                else "held"
                            )
                        trace.extend(results)
                    elif arm == "cached" and op in "RD":
                        trace.append("cached")
                    elif op == "R":
                        reply = call(op)
                        trace.append("committed" if reply else "held")
                    else:
                        trace.append(call(op, reply))
                writer.writerow([key, mode, kind, steps, " ".join(trace)])


if __name__ == "__main__":
    if sys.argv[1] not in ("stage", "recover"):
        raise ValueError("unknown phase")
    run(Path(sys.argv[2]), sys.argv[1])
