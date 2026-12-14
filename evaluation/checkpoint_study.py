"""Offline permutation and durable producer recovery study."""

from contextlib import closing, ExitStack
import csv
from itertools import permutations
from pathlib import Path
import sqlite3
import sys

from evaluation.producer_checkpoint import (
    ROSTER,
    SINK,
    SOURCE,
    checkpoint,
    deliver,
    evaluate,
    produce,
)
from evaluation.queue_study import setup
from evaluation.finalisation import ballot
from evaluation.evidence import require

PRIOR = Path("output/suite13-queue-20261214")
# G,R,W events; g,m,o final checkpoints. f is a deliberately false monitor prefix.
CASES = {
    "lost_ack": ("GRgm", "o"),
    "partition": ("Ggo", "mR"),
    "lost_event": ("Ggmo", "R"),
    "withdraw_partition": ("Ggo", "mRW"),
    "delayed_withdraw": ("GRgmo", "W"),
    "permanent_gap": ("GRgmo", "m"),
    "duplicate": ("GGggRRm", "oom"),
    "used": ("GRgmo", "GRgmo"),
    "false_prefix": ("GRgfo", "Wm"),
    "conflicting_final": ("GRgfm", "oW"),
    "false_grant": ("GRgmo", "o"),
    "late_origin": ("GRgm", "o"),
    "wrong_batch": ("GRgx", "om"),
    "conflicting_event": ("GRbgm", "o"),
    "silent_missing": ("GRgm", "m"),
}


def fixtures():
    for mode in ("direct", "choice"):
        for kind, (pre, post) in CASES.items():
            yield mode + "_" + kind, mode, kind, pre, post
    with (
        closing(
            sqlite3.connect(
                (PRIOR / "queue.sqlite").resolve().as_uri() + "?mode=ro", uri=True
            )
        ) as old,
        (PRIOR / "trials.csv").open() as f,
    ):
        for r in csv.DictReader(f):
            if r["kind"] == "boundary":
                order = old.execute(
                    "SELECT op FROM audit WHERE id=? ORDER BY seq", (r["id"],)
                )
                # Request consumption after every packet, including each earlier close or retry.
                seq = "".join(
                    {
                        "participation:close": "m",
                        "consumer:consume": "o",
                        "participation:withdraw": "W",
                    }.get(op, "")
                    for (op,) in order
                )
                yield r["id"], r["mode"], "replay", "GRgo", seq
                yield (
                    r["id"] + "_false",
                    r["mode"],
                    "replay_false",
                    "GRgo",
                    seq.replace("m", "f"),
                )


def packets(db, key, token, withdraw, stage):
    data = {
        "grant": [token],
        "monitor": ["ready"] + (["withdraw"] if withdraw else []),
        "observer": [],
    }
    messages = {}
    for src, values in data.items():
        conn = db[src]
        if stage:
            for v in values:
                produce(conn, key, src, v)
        messages[src[0]] = produce(conn, key, src)
        for n, body in conn.execute(
            "SELECT seq,body FROM events WHERE batch=? ORDER BY seq", (key,)
        ):
            messages[{"ready": "R", "withdraw": "W"}.get(body, "G")] = (
                src,
                "event",
                n,
                body,
            )
    messages["f"] = checkpoint(key, "monitor", ["ready"])
    messages["x"] = checkpoint("different", "monitor", ["ready"])
    messages["b"] = ("monitor", "event", 1, "other")
    return messages


def run(folder, stage):
    with ExitStack() as stack:
        db = {
            src: stack.enter_context(
                closing(sqlite3.connect(folder / (src + ".sqlite")))
            )
            for src in (*ROSTER, "sink")
        }
        if stage:
            for src, conn in db.items():
                conn.executescript(SINK if src == "sink" else SOURCE)
        out = csv.writer(
            stack.enter_context(
                (folder / ("stage.csv" if stage else "resume.csv")).open(
                    "x", newline=""
                )
            )
        )
        out.writerow(["batch", "mode", "kind", "sequence", "trace", "effects"])
        for key, mode, kind, pre, post in fixtures():
            s, ops = setup(key, mode)
            token = ballot(s, ops["V"][2])[0]
            seq = pre if stage else post
            msgs = packets(
                db, key, token, "W" in pre + post or kind == "permanent_gap", stage
            )
            if not stage and kind == "late_origin":
                try:
                    produce(db["monitor"], key, "monitor", "withdraw")
                except ValueError as err:
                    require(str(err) == "batch already closed")
                else:
                    raise AssertionError("reopened stream")
            trace = [deliver(db["sink"], key, token, msgs[c]) for c in seq]
            count = (
                db["sink"]
                .execute("SELECT count(*) FROM effects WHERE batch=?", (key,))
                .fetchone()[0]
            )
            out.writerow([key, mode, kind, seq, " ".join(trace), count])
        if stage:
            with (folder / "orders.csv").open("x", newline="") as f:
                writer = csv.writer(f)
                for codes in ("GRgmo", "GRWgmo"):
                    key = "orders" + codes
                    msgs = packets(db, key, "token", "W" in codes, True)
                    for perm in permutations(codes):
                        seq = [msgs[c] for c in perm]
                        trace = [
                            evaluate(key, "token", seq[:i])
                            for i in range(1, len(seq) + 1)
                        ]
                        writer.writerow(["".join(perm), *trace])


if __name__ == "__main__":
    require(sys.argv[1] in ("stage", "resume"))
    run(Path(sys.argv[2]), sys.argv[1] == "stage")
