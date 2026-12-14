"""Run 'stage' then 'resume' in separate interpreters."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier
import csv
import sqlite3
import sys
import time
from evaluation.participation_queue import SCHEMA, step
from evaluation.review_capture import Snapshot
from evaluation.evidence import require

PRIOR = Path("output/suite13-finalisation-20261214")


def setup(key, mode):
    s = Snapshot(
        key, 1, (("yes", "engages"), ("no", "misses")) if mode == "choice" else ()
    )
    a, b = list(s.references()) if s.options else ["engages", "misses"]
    return s, {
        "G": ("participation", "grant", a),
        "V": ("review", "vote", a),
        "g": ("delivery", "grant", a),
        "v": ("delivery", "vote", a),
        "W": ("participation", "withdraw"),
        "w": ("delivery", "withdraw"),
        "P": ("participation", "pending"),
        "D": ("participation", "decline"),
        "S": ("participation", "close"),
        "C": ("consumer", "consume", a),
        "F": ("review", "close"),
        "B": ("review", "vote", b),
        "X": ("consumer", "consume", b),
        "H": ("review", "grant", a),
    }


def replays():
    with (
        closing(
            sqlite3.connect(
                (PRIOR / "audit.sqlite").resolve().as_uri() + "?mode=ro", uri=True
            )
        ) as db,
        (PRIOR / "trials.csv").open() as f,
    ):
        for r in csv.DictReader(f):
            if r["kind"] not in ("register_race", "withdraw_race", "refusal_race"):
                continue
            old = db.execute(
                "SELECT op,result FROM log WHERE id=? ORDER BY seq", (r["id"],)
            ).fetchall()
            codes = {
                "grant": "Gg",
                "submit": "Vv",
                "consume": "C",
                "pending": "P",
                "withdraw": "W",
                "decline": "D",
            }
            seq = "".join(codes[op.split(":")[1]] for op, _ in old)
            yield r["id"], r["mode"], seq, any(x == "consumed" for _, x in old)


def stage(folder):
    path = folder / "queue.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript(SCHEMA)
    with (folder / "stage.csv").open("x", newline="") as f:
        out = csv.writer(f)
        for mode in ("direct", "choice"):
            for name, pre, post in [
                ("open", "GVgvC", "SC"),
                ("gap", "GVgSC", "vCC"),
                ("withdraw", "GVWgvSC", "wCC"),
                ("used", "GVgvSC", "CC"),
            ]:
                key = mode + "_" + name
                s, ops = setup(key, mode)
                for k in pre:
                    step(path, s, *ops[k])
                out.writerow([key, mode, pre, post])


def resume(folder):
    path = folder / "queue.sqlite"
    with (
        (folder / "trials.csv").open("x", newline="") as f,
        ThreadPoolExecutor(3) as pool,
    ):
        out = csv.writer(f)
        out.writerow(
            [
                "id",
                "kind",
                "mode",
                "before",
                "race",
                "after",
                "prior_effect",
                "delay_ms",
                "elapsed_ms",
                "effects",
            ]
        )

        def trial(
            kind, mode, pre, race="", post="", key=None, prior="", delay=None, staged=""
        ):
            key = key or f"{kind}_{mode}_{time.monotonic_ns()}"
            s, ops = setup(key, mode)

            def send(k):
                return step(path, s, *ops[k])

            for k in pre:
                send(k)
            if race:
                gate = Barrier(len(race), timeout=20)

                def worker(k):
                    gate.wait()
                    return send(k)

                list(pool.map(worker, race))
            if delay is not None:
                start = time.perf_counter_ns()
                if delay:
                    time.sleep(delay / 1000)
            for k in post:
                send(k)
            elapsed = (
                (time.perf_counter_ns() - start) / 1e6 if delay is not None else ""
            )
            with closing(sqlite3.connect(path)) as db:
                count = db.execute(
                    "SELECT count(*) FROM effects WHERE id=?", (key,)
                ).fetchone()[0]
            out.writerow(
                [
                    key,
                    kind,
                    mode,
                    staged + pre,
                    race,
                    post,
                    prior,
                    delay,
                    elapsed,
                    count,
                ]
            )

        with (folder / "stage.csv").open() as src:
            for key, mode, pre, post in csv.reader(src):
                trial(
                    "restart",
                    "direct" if mode == "direct" else "choice",
                    "",
                    post=post,
                    key=key,
                    staged=pre,
                )
        for key, mode, seq, old in replays():
            trial("replay", mode, seq, post="SC", key=key, prior=int(old))
        for mode in ("direct", "choice"):
            for name, seq in {
                "missing_grant": "HVvSC",
                "missing_close": "GVgvFC",
                "gap": "GVgSC",
                "conflict": "GVBgvSC",
                "reorder": "VGSCvCgC",
                "duplicates": "GGVVSSggvvCCC",
                "delayed_veto": "GVWgvSCwC",
                "late_veto": "GVgvSWC",
                "substitution": "GVgvSX",
                "false_grant": "GVgvSC",
                "after_effect": "GVgvSCWC",
            }.items():
                trial(name, mode, seq)
            for _ in range(10):
                trial("open_race", mode, "GVgv", "WCC", "SC")
                trial("boundary", mode, "GVgv", "WSC", "C")
                trial("retries", mode, "GVgvS", "CCC", "C")
        for i in range(20):
            for j in range(3):
                trial(
                    "latency",
                    ("choice", "direct")[i % 2],
                    "GVgv",
                    post="SC",
                    delay=(0, 10, 50)[(i + j) % 3],
                )


if __name__ == "__main__":
    require(sys.argv[1] in ("stage", "resume"))
    (stage if sys.argv[1] == "stage" else resume)(Path(sys.argv[2]))
