"""Correct the frozen collector's mixed list/tuple issue and score both matrices."""

import csv
import json
import sys
from pathlib import Path
from collections import Counter, defaultdict
from evaluation.completion_matrix import grade, design
from evaluation.completion_protocol import digest, require
from evaluation.completion_catalogue import dump


def score(record):
    # Canonicalise the key representation across both collectors and stored JSON.
    result = record["result"]
    keys = sorted(set(tuple(x) for x in result["credits"]))
    require(len(keys) == len(result["credits"]))
    return grade(dict(record, result=dict(result, credits=[list(x) for x in keys])))


def analyse(root):
    dest = root / "corrected"
    dest.mkdir()
    summary = []
    twins = defaultdict(list)
    log = []
    for m in "AB":
        prior = "0" * 64
        results = []
        with (
            (root / "main" / (m + ".csv")).open() as table,
            (root / "main" / (m + ".jsonl")).open() as data,
        ):
            for spec, original, (checksum, t) in zip(
                design(m), csv.DictReader(table), map(json.loads, data), strict=True
            ):
                require(t["spec"] == spec and digest([prior, t]) == checksum)
                prior = checksum
                out = score(t)
                for field, value in out.items():
                    if str(value) != original[field]:
                        require(field == "visible_credited" and m == "A")
                        log.append(
                            dict(
                                id=spec["id"],
                                field=field,
                                old=original[field],
                                new=value,
                            )
                        )
                results.append(out)
                if m == "B":
                    obs = t["result"]
                    key = tuple(
                        spec[x]
                        for x in ("cut", "fault", "layout", "policy", "checkpoint")
                    )
                    old = any(
                        e[:2] == ["effect", "primary"]
                        for e in t["oracle"][: t["oracle"].index(["interrupted"])]
                    )
                    twins[key].append((spec["id"], obs["visible_digest"], old))
        dump(dest / (m + ".csv"), results)
        for policy in sorted(set(z["policy"] for z in results)):
            for subset in (
                ["all", "valid", "fanout", "race", "withdrawn"]
                if m == "A"
                else [
                    "all",
                    "intact",
                    "prefix",
                    "refill",
                    "holder",
                    "conflict",
                    "rollback",
                ]
            ):
                rows = [
                    x
                    for x in results
                    if x["policy"] == policy
                    and (
                        subset == "all" or x.get("fault", x.get("condition")) == subset
                    )
                ]
                sums = Counter()
                for x in rows:
                    for field in "posts repeat revoked off_route wrong_person double_credit invented visible visible_credited deferred notification unrelated skipped".split():
                        sums[field] += x[field]
                    sums["ever_credited"] += bool(x["distinct_credits"])
                    sums["unknown_after"] += x["after"] == "unknown"
                    sums["unknown_before"] += x["before"] == "unknown"
                    sums["clean_current"] += bool(
                        x["visible_credited"]
                        and x["posts"] == 1
                        and not x["off_route"]
                        and not x["revoked"]
                    )
                summary.append(
                    dict(matrix=m, policy=policy, subset=subset, n=len(rows), **sums)
                )
    dump(dest / "summary.csv", summary)
    dump(dest / "changes.csv", log)
    dump(
        dest / "twins.csv",
        [
            dict(
                cut=k[0],
                fault=k[1],
                layout=k[2],
                policy=k[3],
                checkpoint=k[4],
                left=a[0],
                right=b[0],
                same=a[1] == b[1],
                opposite=a[2] != b[2],
                left_hash=a[1],
                right_hash=b[1],
            )
            for k, (a, b) in twins.items()
        ],
    )
    print(
        len(log),
        "corrected cells;",
        sum(a[1] == b[1] and a[2] != b[2] for a, b in twins.values()),
        "indistinguishable opposite pairs",
    )


if __name__ == "__main__":
    analyse(Path(sys.argv[1]))
