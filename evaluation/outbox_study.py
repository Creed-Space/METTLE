"""Staged local experiment. Use one independent Python invocation per phase."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
import hashlib
from pathlib import Path
import sqlite3
import sys
from threading import Barrier

from evaluation.admission import SINK, WITNESS, compare
from evaluation.admission_study import evidence
from evaluation.evidence import require
from evaluation.sender_outbox import (
    SCHEMA,
    ROUTES,
    connect,
    consume,
    enqueue,
    drain,
    seal,
)

PRIOR = Path("output/suite13-admission-20261214/trials.csv")
SHA = "d7d33aaedbaea087c5c9e6caa28a6936576b8fbe83d830c9d14a50e2249f59b5"
KINDS = (
    "valid",
    "grant_outage",
    "grant_ack_loss",
    "withdraw_ack_loss",
    "sink_down",
    "witness_down",
    "restart_before_send",
    "open",
    "after_effect",
    "unrecorded",
    "pre_grant_veto",
    "permanent",
)
CANCEL = {
    "joint_omission",
    "both_lost",
    "sink_down",
    "witness_down",
    "withdraw_ack_loss",
    "permanent",
    "pre_grant_veto",
}


def cases():
    require(hashlib.sha256(PRIOR.read_bytes()).hexdigest() == SHA)
    with PRIOR.open() as f:
        for r in csv.DictReader(f):
            if r["kind"] in ("both_lost", "joint_omission", "false_grant"):
                yield r["batch"], r["mode"], r["kind"]
    for mode in ("direct", "choice"):
        for kind in KINDS:
            yield mode + "_" + kind, mode, kind
        for kind in ("race", "retry", "pending_race"):
            for i in range(10):
                yield f"{mode}_{kind}_{i}", mode, kind


def write(folder, phase, rows):
    with (folder / (phase + ".csv")).open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["batch", "kind", "trace", "acks", "receiver", "effects"])
        with (
            closing(connect(folder, "sender")) as sender,
            closing(connect(folder, "sink")) as db,
        ):
            db.execute(
                "ATTACH DATABASE ? AS witness", (str(folder / "witness.sqlite"),)
            )
            for b, mode, k in cases():
                token, _ = evidence(b, mode)
                n = sender.execute(
                    "SELECT count(*) FROM acks WHERE batch=?", (b,)
                ).fetchone()[0]
                count = db.execute(
                    "SELECT count(*) FROM effects WHERE batch=?", (b,)
                ).fetchone()[0]
                writer.writerow(
                    [b, k, " ".join(rows.get(b, [])), n, compare(db, b, token), count]
                )


def stage(folder):
    for name, schema in (("sender", SCHEMA), ("sink", SINK), ("witness", WITNESS)):
        with closing(sqlite3.connect(folder / (name + ".sqlite"))) as db:
            db.executescript(schema)
    offline, lost = set(), set()
    with closing(connect(folder, "sender")) as db:
        for b, mode, k in cases():
            token, _ = evidence(b, mode)
            if k == "pre_grant_veto":
                enqueue(db, b)
            enqueue(db, b, token)
            if k != "open":
                seal(db, b)
            if k in CANCEL and k != "pre_grant_veto":
                enqueue(db, b)
            for route in ROUTES:
                if k in ("grant_outage", "restart_before_send"):
                    offline.add((b, "grant", route))
                if k in ("joint_omission", "both_lost", "permanent", route + "_down"):
                    offline.add((b, "withdraw", route))
                if k in ("grant_ack_loss", "withdraw_ack_loss"):
                    lost.add((b, k.split("_")[0], route))
    drain(folder, offline, lost)
    results = {}
    for b, mode, k in cases():
        if k not in ("race", "retry", "pending_race"):
            results[b] = [consume(folder, b, evidence(b, mode)[0])]
    write(folder, "stage", results)


def race(folder):
    results = {}
    with ThreadPoolExecutor(3) as pool, closing(connect(folder, "sender")) as db:
        for b, mode, k in cases():
            token, _ = evidence(b, mode)
            if k == "open":
                seal(db, b)
            if k in ("pending_race", "after_effect"):
                enqueue(db, b)
            if k in ("pending_race", "race", "retry"):
                barrier = Barrier(3, timeout=20)

                def worker(i):
                    barrier.wait()
                    if i == 0 and k == "race":
                        with closing(connect(folder, "sender")) as conn:
                            return enqueue(conn, b)
                    return consume(folder, b, token)

                results[b] = list(pool.map(worker, range(3)))
            else:
                results[b] = []
            results[b].append(consume(folder, b, token))
    write(folder, "race", results)


def recover(folder):
    offline = {
        (b, "withdraw", route)
        for b, _, k in cases()
        if k == "permanent"
        for route in ROUTES
    }
    drain(folder, offline)
    drain(folder, offline)
    results = {}
    for b, mode, k in cases():
        token, _ = evidence(b, mode)
        results[b] = [consume(folder, b, token), consume(folder, b, token)]
    write(folder, "recover", results)


if __name__ == "__main__":
    {"stage": stage, "race": race, "recover": recover}[sys.argv[1]](Path(sys.argv[2]))
