"""Replay previous premature receipts and run barrier-started SQLite trials."""

import csv
import hashlib
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier

from evaluation.finalisation import SCHEMA, apply, scope
from evaluation.review_capture import Snapshot
from evaluation.evidence import require

PRIOR = Path("output/suite13-participation-20261214/results.csv")
SHA = "742df99f493a1530ffaa2577e39aee0a38b0b4187658419ec9b472b1cb844017"


def commands(s):
    a, b = list(s.references()) if s.options else ["engages", "misses"]
    return {
        "G": ("participation", "grant", 0, a),
        "R": ("participation", "grant", 1, a),
        "P": ("participation", "pending"),
        "W": ("participation", "withdraw"),
        "D": ("participation", "decline"),
        "V": ("review", "submit", None, a),
        "B": ("review", "submit", None, b),
        "F": ("review", "grant", 0, a),
        "C": ("consumer", "consume", 1, a),
        "N": ("consumer", "consume", 2, a),
        "X": ("consumer", "consume", 1, b),
        "H": ("participation", "grant", 0, b),
    }


def trials():
    require(hashlib.sha256(PRIOR.read_bytes()).hexdigest() == SHA)
    with PRIOR.open() as file:
        for row in csv.DictReader(file):
            if row["kind"] == "late_veto" and row["run"]:
                seq = "".join("GVW"[int(i)] + "C" for i in row["order"])
                for prefix in ("", "P"):
                    yield (
                        row["mode"],
                        "registered" if prefix else "delayed",
                        row["run"],
                        prefix + seq,
                        "",
                        "C",
                    )
    for mode in ("direct", "choice"):
        for kind, seq in {
            "missing": "VFC",
            "stale": "GVRCCN",
            "conflict": "GVBC",
            "wrong_ballot": "GVX",
            "decline": "DGVCRN",
            "pending": "GVPCRNWC",
            "false_grant": "GVC",
            "false_choice": "HBX",
            "replayed_grant": "GVGCC",
            "superseded": "GVRC",
            "late_retry": "GVCWCC",
        }.items():
            yield mode, kind, "", seq, "", ""
        for kind, pre, race, post in [
            ("retries", "GV", "CCC", "C"),
            ("renewal", "GV", "RCC", "CN"),
            ("pending_race", "GVP", "WCC", "C"),
            ("withdraw_race", "GV", "WCC", "C"),
            ("register_race", "GV", "PCC", "WC"),
            ("refusal_race", "GV", "DCC", "C"),
        ]:
            for _ in range(10):
                yield mode, kind, "", pre, race, post


def main(folder):
    path = folder / "audit.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.executescript(SCHEMA)
    with (
        (folder / "trials.csv").open("x", newline="") as f,
        ThreadPoolExecutor(3) as pool,
    ):
        writer = csv.writer(f)
        writer.writerow(("id", "mode", "kind", "prior", "before", "race", "after"))
        for n, (mode, kind, prior, pre, race, post) in enumerate(trials()):
            s = Snapshot(
                str(n),
                1,
                (("yes", "engages"), ("no", "misses")) if mode == "choice" else (),
            )
            cmd = commands(s)
            for op in pre:
                apply(path, s, *cmd[op])
            if race:
                barrier = Barrier(len(race), timeout=20)

                def worker(op):
                    barrier.wait()
                    return apply(path, s, *cmd[op])

                list(pool.map(worker, race))
            for op in post:
                apply(path, s, *cmd[op])
            writer.writerow((scope(s), mode, kind, prior, pre, race, post))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
