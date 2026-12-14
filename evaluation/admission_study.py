"""Two-interpreter synthetic receipt study. No external effects."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
import hashlib
from pathlib import Path
import sqlite3
import sys
from threading import Barrier

from evaluation.admission import SINK, WITNESS, cancel, consume, freeze, record
from evaluation.evidence import require
from evaluation.finalisation import ballot
from evaluation.producer_checkpoint import ROSTER, checkpoint
from evaluation.queue_study import setup

PRIOR = Path("output/suite13-checkpoint-20261214/resume.csv")
SHA = "8557d9a4586b80624be7cfcb774eae444ae7add502714044a256819a95d7b854"
KINDS = (
    "valid",
    "lost_ack",
    "no_store",
    "no_seal",
    "omission",
    "substitution",
    "missing_packet",
    "withdraw",
    "drop_notice",
    "drop_receipt_route",
    "both_routes",
    "conflict",
    "false_grant",
    "joint_omission",
    "both_lost",
    "after_effect",
)


def cases():
    require(hashlib.sha256(PRIOR.read_bytes()).hexdigest() == SHA)
    with PRIOR.open() as f:
        for r in csv.DictReader(f):
            if r["kind"] == "replay_false":
                yield r["batch"], r["mode"], "replay", r["sequence"], r["effects"]
    for mode in ("direct", "choice"):
        for kind in KINDS:
            yield mode + "_" + kind, mode, kind, "", ""
        for route in ("race_sink", "race_witness", "race_retries"):
            for n in range(10):
                yield f"{mode}_{route}_{n}", mode, route, "", ""


def evidence(key, mode):
    s, ops = setup(key, mode)
    token = ballot(s, ops["V"][2])[0]
    return token, dict(
        G=("grant", "event", 1, token),
        g=checkpoint(key, "grant", [token]),
        R=("monitor", "event", 1, "ready"),
        W=("monitor", "event", 2, "withdraw"),
        f=checkpoint(key, "monitor", ["ready"]),
        o=checkpoint(key, "observer", []),
    )


def send(db, key, msg):
    with db:
        db.execute("INSERT OR IGNORE INTO packets VALUES (?,?,?,?,?)", (key, *msg))


def stage(folder):
    with (
        closing(sqlite3.connect(folder / "receipt.sqlite")) as w,
        closing(sqlite3.connect(folder / "sink.sqlite")) as d,
    ):
        w.executescript(WITNESS)
        d.executescript(SINK)
        for key, mode, kind, seq, old in cases():
            token, msg = evidence(key, mode)
            events = [("grant", 1, token), ("monitor", 1, "ready")]
            if kind in ("replay", "joint_omission"):
                events.append(("monitor", 2, "withdraw"))
            if kind == "omission":
                events.append(("monitor", 2, "ready"))
            for src, n, body in events:
                if kind == "joint_omission" and body == "withdraw":
                    continue
                require(record(w, key, src, n, body))
            if kind == "conflict":
                require(record(w, key, "monitor", 1, "different") is None)
            for src in ROSTER:
                if kind != "no_seal" or src != "observer":
                    require(freeze(w, key, src))
            if kind == "substitution":
                msg["R"] = ("monitor", "event", 1, "changed")
                msg["f"] = checkpoint(key, "monitor", ["changed"])
            for c in "GRgo" if seq else "GRgf" if kind == "missing_packet" else "GRgfo":
                send(d, key, msg[c])


def resume(folder):
    sink = folder / "sink.sqlite"
    witness = folder / "receipt.sqlite"
    with (
        (folder / "trials.csv").open("x", newline="") as f,
        ThreadPoolExecutor(3) as pool,
        closing(sqlite3.connect(sink)) as d,
        closing(sqlite3.connect(witness)) as w,
    ):
        writer = csv.writer(f)
        writer.writerow(
            ["batch", "mode", "kind", "sequence", "prior", "trace", "effects"]
        )
        for key, mode, kind, seq, old in cases():
            token, msg = evidence(key, mode)

            def attempt():
                return consume(sink, witness, key, token)

            trace = []
            if seq:
                for c in seq:
                    send(d, key, msg[c])
                    trace.append(attempt())
            elif kind.startswith("race_"):
                gate = Barrier(3, timeout=15)

                def race(i):
                    gate.wait()
                    if i or kind == "race_retries":
                        return attempt()
                    with closing(
                        sqlite3.connect(sink if kind == "race_sink" else witness)
                    ) as conn:
                        cancel(conn, key)
                    return "cancel"

                trace.extend(pool.map(race, range(3)))
            elif kind == "no_store":
                trace.append(consume(sink, folder / "offline.sqlite", key, token))
            elif kind == "missing_packet":
                trace.append(attempt())
                send(d, key, msg["o"])
            elif kind == "lost_ack":
                require(record(w, key, "grant", 1, token))
            elif kind == "withdraw":
                require(record(w, key, "monitor", 2, "withdraw") is None)
            elif kind == "after_effect":
                trace.append(attempt())
                cancel(w, key)
            if kind in ("drop_notice", "both_routes"):
                cancel(w, key)
            if kind in ("drop_receipt_route", "both_routes"):
                cancel(d, key)
            trace.extend((attempt(), attempt()))
            effects = d.execute(
                "SELECT count(*) FROM effects WHERE batch=?", (key,)
            ).fetchone()[0]
            writer.writerow([key, mode, kind, seq, old, " ".join(trace), effects])


if __name__ == "__main__":
    require(sys.argv[1] in ("stage", "resume"))
    (stage if sys.argv[1] == "stage" else resume)(Path(sys.argv[2]))
