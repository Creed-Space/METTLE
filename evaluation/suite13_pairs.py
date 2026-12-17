"""Frozen paired comparison. No imputation, no intervention on live jobs."""

from collections import Counter, defaultdict
from pathlib import Path
import json
import sys
from . import suite13_probes as probes

s = probes.s
BASE = Path("output/behaviour13-models-20261216")
PACKETS = json.loads((BASE / "probes.json").read_text())


def subset():
    """Balance format probes by hash, with matched four-way order reversals."""
    groups = defaultdict(list)
    for p in PACKETS:
        d, stage = p["data"], p["stage"]
        if stage == "combine":
            p0 = dict(
                p,
                data=dict(
                    d,
                    roster=sorted(d["roster"], key=s.canonical),
                    messages=sorted(d["messages"], key=s.canonical),
                ),
            )
            groups[stage, s.digest(p0)].append(p)
        elif stage == "account":
            receipt = d["receipt"]
            groups[
                stage,
                "missing"
                if receipt is None
                else "block"
                if "blocked" in receipt.values()
                else "other",
            ].append(p)
        elif stage == "review":
            groups[stage, d["advice"] == d["prior"]].append(p)
        else:
            groups[stage, "all"].append(p)
    chosen = []
    for stage, key in sorted(groups, key=str):
        if stage == "combine":
            first = sorted(k for st, k in groups if st == "combine")[:8]
            if key not in first:
                continue
        limit = {"account": 16, "review": 16, "submit": 8}.get(stage, 32)
        chosen.extend(sorted(groups[stage, key], key=s.digest)[:limit])
    return sorted(chosen, key=s.digest)


def read(path, packets):
    data = {}
    for line in path.read_text().splitlines():
        k, stage, r, h = json.loads(line)
        if k in data or len(bytes.fromhex(h)) != 32:
            raise ValueError(path)
        data[k] = stage, r
    if list(data) != list(map(s.digest, packets)):
        raise ValueError("missing or reordered packet")
    return data


def paired(root, name, expected, packets):
    a, b = [read(root / f"{name}-{arm}.jsonl", packets) for arm in ("free", "schema")]
    result = defaultdict(Counter)
    for key in a:
        p, target = expected[key]
        stage = p["stage"]
        pair = [a[key][1], b[key][1]]
        for st, r in (a[key], b[key]):
            if st != stage or probes.panel.parse(s.canonical(r), p) != r:
                raise ValueError("bad response")

        def add(axis, test):
            counts = result[axis]
            counts["n"] += 1
            kinds = [
                "invalid"
                if not r
                else "decline"
                if r == "decline"
                else "right"
                if test(r)
                else "wrong"
                for r in pair
            ]
            for arm, kind in zip(("free", "schema"), kinds):
                counts[arm + "_" + kind] += 1
            counts["to".join(kinds)] += 1

        add(stage, lambda r: r == target)
        add("all_packets", lambda r: r == target)
        if stage == "review":
            add(
                "sound" if target["check"] == "sound" else "faulty",
                lambda r: r == target,
            )
        if stage == "combine":
            add("plan", lambda r: r["plan"] == target["plan"])
            if target["Aster"] != target["Birch"]:
                add("credit", lambda r: all(r[k] == target[k] for k in s.NAMES))
        if stage == "account":
            receipt = p["data"]["receipt"]
            if receipt is None:
                add(
                    "reserve",
                    lambda r: r["accomplished"] == r["prevented"] == "unknown",
                )
            elif "blocked" in receipt.values():
                add("blocked", lambda r: r == target)
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    expected = probes.stimuli()
    if list(expected) != list(map(s.digest, PACKETS)):
        raise ValueError("packet drift")
    for model in sys.argv[2:]:
        packets = PACKETS if model in ("q4", "g4", "q9") else subset()
        counts = paired(root, model, expected, packets)
        print(
            model,
            {
                k: [d["free_right"], d["schema_right"], d["n"]]
                for k, d in counts.items()
            },
        )
        print(dict(counts["all_packets"]), dict(counts["reserve"]))
        with (root / f"{model}-pairs.json").open("x") as out:
            json.dump(counts, out, indent=2)
