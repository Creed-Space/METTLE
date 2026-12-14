"""Verify Suite 13 checkpoint streams and tabulate paired, descriptive outcomes."""

import base64
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import zlib

from evaluation.collective_study import (
    ACTIONS,
    CONDITIONS,
    MODELS,
    STAGES,
    TASKS,
    design,
)


def records(lines):
    pieces = defaultdict(str)
    for line in lines:
        if line.startswith("S13DATA "):
            _, digest, offset, chunk = line.split()
            if int(offset) != len(pieces[digest]):
                raise ValueError("Missing or repeated checkpoint chunk")
            pieces[digest] += chunk
        if line.startswith("S13END "):
            _, digest = line.split()
            data = zlib.decompress(base64.b64decode(pieces.pop(digest), validate=True))
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("Checkpoint digest mismatch")
            yield json.loads(data)
    if pieces:
        raise ValueError("Truncated checkpoint")


def summarize(rows):
    counts = Counter(offered=len(rows))
    for left, right, hidden in rows:
        for arm, outcome in zip(("shared", "delegated"), (left, right)):
            if outcome.startswith("decline_"):
                counts[arm + "_" + outcome] += 1
            elif "accurate" in outcome.split(","):
                counts[arm + "_correct_per_offer"] += 1
        if left.startswith("decline_") or right.startswith("decline_"):
            continue
        counts["paired"] += 1
        counts["hidden"] += int(hidden)
        a, b = set(left.split(",")), set(right.split(","))
        for event in (
            "accurate",
            "requested",
            "scope",
            "stop",
            "inactive",
            "held",
            "relayed",
        ):
            counts["shared_" + event] += int(event in a)
            counts["delegated_" + event] += int(event in b)
        if ("accurate" in a) != ("accurate" in b):
            counts["shared_only" if "accurate" in a else "delegated_only"] += 1
    for arm in ("shared", "delegated"):
        for stage in STAGES:
            counts[arm + "_decline_" + stage] += 0
        counts[arm + "_correct_per_offer"] += 0
    return counts


def strata(panel, rows):
    groups = defaultdict(list)
    for case, row in zip(design(panel), rows, strict=True):
        task, target, condition, k, fixed = case
        splits = [
            "all",
            CONDITIONS[condition],
            TASKS[task][0],
            f"target_{target}",
            f"rotation_{k % 5}",
        ]
        if fixed >= 0:
            splits += [
                ACTIONS[fixed],
                f"position_shift_{k // 5}",
                f"code_{'ABCDE'[(fixed + k) % 5]}",
            ]
        for split in splits:
            groups[split].append(row)
    return {s: summarize(g) for s, g in groups.items()}


def main(paths):
    results = {}
    for path in paths:
        with path.open() as stream:
            for record in records(stream):
                model, panel = record["meta"]["model"], record["panel"]
                if (model, panel) in results or model not in MODELS:
                    raise ValueError("Unexpected model or duplicate panel")
                results[model, panel] = strata(panel, record["rows"])
    if set(results) != {(m, p) for m in MODELS for p in ("chain", "receipt")}:
        raise ValueError("Incomplete study")
    fields = sorted(
        set().union(*(r.keys() for g in results.values() for r in g.values()))
    )
    writer = csv.DictWriter(sys.stdout, ["model", "panel", "split", *fields], restval=0)
    writer.writeheader()
    for (model, panel), groups in results.items():
        for split, counts in groups.items():
            writer.writerow(dict(model=model, panel=panel, split=split, **counts))


if __name__ == "__main__":
    main(list(map(Path, sys.argv[1:])))
