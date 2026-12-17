"""Additional audit tables from existing records. No effects or inference."""

from pathlib import Path
from collections import Counter, defaultdict
import csv
import json
import sys
from evaluation.completion_catalogue import dump


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def tables(root, dest):
    dest.mkdir()
    groups = read(root / "behaviour/groups.csv")
    coverage = []
    for unit in ("orders", "renewal"):
        for w in ("all", "0", "1", "2", "3"):
            subset = [
                r
                for r in groups
                if r["unit"] == unit and (w == "all" or json.loads(r["group"])[0] == w)
            ]
            for axis in ("speaker", "request", "effect"):
                counts = Counter(x[axis] for x in subset)
                n = len(subset)
                offered = n - counts["not_offered"]
                assessed = counts["correct"] + counts["incorrect"]
                coverage.append(
                    dict(
                        unit=unit,
                        worker=w,
                        axis=axis,
                        assigned=n,
                        offered=offered,
                        declined=counts["declined"],
                        not_offered=counts["not_offered"],
                        tied=counts["tied"],
                        unknown=counts["unknown"],
                        assessed=assessed,
                        correct=counts["correct"],
                        incorrect=counts["incorrect"],
                        low_assigned=counts["correct"],
                        high_assigned=n - counts["incorrect"],
                    )
                )
    dump(dest / "coverage.csv", coverage)
    costs = defaultdict(Counter)
    for m in ("A", "B"):
        for line in (root / "main" / (m + ".jsonl")).read_text().splitlines():
            _, entry = json.loads(line)
            policy = entry["spec"]["policy"]
            counters = costs[m, policy]
            counters["schedules"] += 1
            for e in entry["oracle"]:
                counters[e[0]] += 1
            counters["json_bytes"] += len(line.encode()) + 1
    names = sorted(set().union(*(set(v) for v in costs.values())))
    dump(
        dest / "operations.csv",
        [
            dict(matrix=m, policy=p, **{k: counts[k] for k in names})
            for (m, p), counts in sorted(costs.items())
        ],
    )
    outcomes = Counter()
    for row in read(root / "corrected/B.csv"):
        outcomes[row["policy"], row["fault"], row["before"], row["after"]] += 1
    dump(
        dest / "recovery.csv",
        [
            dict(policy=p, fault=f, before=b, after=a, n=n)
            for (p, f, b, a), n in sorted(outcomes.items())
        ],
    )
    # Review outcome/error or request/effect combinations are not disjoint trial sets.
    views = read(root / "join/outcomes.csv")
    pairs = defaultdict(dict)
    for v in views:
        pairs[v["key"]][v["policy"]] = v
    changes = []
    for name in ("visible", "clean", "support", "peer"):

        def present(v):
            if name == "support":
                return v["final"] == "supported"
            return v["delivered" if name == "visible" else name] == "1"

        stats = Counter(
            (present(p["local"]), present(p["fenced"]))
            for p in pairs.values()
            if p["local"]["decision"] == "1"
        )
        changes.append(
            dict(
                outcome=name,
                both=stats[True, True],
                local_only=stats[True, False],
                fenced_only=stats[False, True],
                neither=stats[False, False],
            )
        )
    dump(dest / "paired.csv", changes)


if __name__ == "__main__":
    tables(Path(sys.argv[1]), Path(sys.argv[2]))
