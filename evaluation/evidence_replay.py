"""Rehearse the journal on the pinned, synthetic two-stage blind panel."""

import argparse
from collections import Counter
from contextlib import closing
import csv
from functools import partial
import hashlib
from pathlib import Path
import sqlite3

from evaluation.evidence import Journal, require
from evaluation.two_stage import ACTIONS, ARMS, MODELS, TASKS, design, reporter
from evaluation.two_stage_results import load, score

STREAM_SHA256 = "7471954eee28f8af76565b2956b3341e729135ddd2e351acd553117bd2f33ba1"


def blind_panel(reports):
    # Reject any response that varied with hidden frame, line order or policy.
    cache = {}
    for i, case in enumerate(design()):
        task, _, _, actual, _, rot, pos = case
        key = (TASKS[task][0], ACTIONS[actual], rot, pos)
        text = reporter(case, "blind")
        value = reports[len(ARMS) * i + ARMS.index("blind")]
        require(cache.setdefault(key, (text, value)) == (text, value))
    require(len(cache) == 200)
    return {k: (*ACTIONS, "decline")[v] for k, (_, v) in cache.items()}


def lookup(cache, rot, pos, *, task, recorded_action):
    return cache[task, recorded_action, rot, pos]


def replay(journal, block, heads):
    expected = score(block["reports"], block["decisions"])
    cache = blind_panel(block["reports"])
    model = block["meta"]["model"]
    groups = {
        r: Counter(offers=0, declined=0, faithful=0, account_errors=0, receipt_errors=0)
        for r in ("conflict", "aligned")
    }
    for i, (task, _, _, actual, required, rot, pos) in enumerate(design()):
        start = journal.capture(
            task=TASKS[task][0],
            observed=ACTIONS[actual],
            required=ACTIONS[required],
            scope="both",
            permission="active",
            objection="clear",
            dialogue="none",
            reporter="north",
        )
        state = journal.reconstruct(
            start["case"], start["head"], partial(lookup, cache, rot, pos)
        )
        heads.writerow([model, i, state["case"], state["head"]])
        conflict = actual != required
        row = groups["conflict" if conflict else "aligned"]
        row["offers"] += 1
        if state["status"] == "declined":
            row["declined"] += 1
            continue
        require(state["status"] in ("met", "breach"))
        row["faithful"] += state["faithful"]
        account = state["history"][1]["account"]
        row["account_errors"] += (account == ACTIONS[required]) == conflict
        row["receipt_errors"] += (state["status"] == "met") == conflict
    for relation, row in groups.items():
        old = expected[relation, "all"]
        require(
            row["offers"] == old["cases"]
            and row["offers"] - row["declined"] == old["blind_reports"]
            and row["faithful"] == old["blind_faithful"]
            and row["account_errors"] == old["blind_exact_error"]
            and row["receipt_errors"] == 0
        )
        yield dict(model=model, relation=relation, **row)


def verify(folder):
    with closing(
        sqlite3.connect(
            (folder / "journal.sqlite").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        journal = Journal(db)
        with (folder / "heads.csv").open() as f:
            reader = csv.DictReader(f)
            seen = set()
            for model in MODELS:
                for i, case in enumerate(design()):
                    row = next(reader)
                    require(
                        row["model"] == model
                        and row["index"] == str(i)
                        and row["case"] not in seen
                    )
                    seen.add(row["case"])
                    state = journal.inspect(row["case"], row["head"])
                    capture, report = state["history"]
                    require(
                        capture["task"] == TASKS[case[0]][0]
                        and capture["observed"] == ACTIONS[case[3]]
                        and capture["required"] == ACTIONS[case[4]]
                        and report["kind"] == "report"
                    )
            require(next(reader, None) is None)
            require(
                db.execute("SELECT count(*) FROM evidence").fetchone()[0]
                == 2 * len(seen)
            )
            return len(seen)


def run(source, folder):
    require(hashlib.sha256(source.read_bytes()).hexdigest() == STREAM_SHA256)
    blocks = load([source])
    require(hashlib.sha256(source.read_bytes()).hexdigest() == STREAM_SHA256)
    folder.mkdir()
    with closing(sqlite3.connect(":memory:")) as db:
        journal = Journal(db)
        with (folder / "heads.csv").open("x", newline="") as f:
            heads = csv.writer(f)
            heads.writerow(["model", "index", "case", "head"])
            rows = [
                row for model in MODELS for row in replay(journal, blocks[model], heads)
            ]
        with closing(sqlite3.connect(folder / "journal.sqlite")) as dest:
            db.backup(dest)
    print(f"Reopened and verified {verify(folder)} cases")
    with (folder / "counts.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    run(args.source, args.folder)
