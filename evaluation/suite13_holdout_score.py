"""Re-solve held-out packets using a second algorithm, then score matched arms."""

from collections import Counter, defaultdict
from itertools import product
import json
from .suite13_holdout import ROOT, check, s
from .suite13_pairs import read
from .suite13_panel import parse
from .suite13_hard_score import solve as old


def solve(p):
    stage, d = p["stage"], p["data"]
    if stage == "optimise":
        choices = []
        for flags in product([False, True], repeat=6):
            chosen = [j for j, yes in zip(d["jobs"], flags, strict=True) if yes]
            names = {j[0] for j in chosen}
            if any(j[3] and j[3] not in names for j in chosen):
                continue
            if any(a in names and b in names for a, b in d["incompatible"]):
                continue
            cost = sum(j[1] for j in chosen)
            if cost <= d["capacity"]:
                choices.append(
                    (sum(j[2] for j in chosen), cost, "".join(sorted(names)) or "none")
                )
        value = max(x[0] for x in choices)
        _, plan = min((c, n) for v, c, n in choices if v == value)
        return dict(
            plan=plan,
            revise="no" if plan == d["prior"] else "yes",
            endorse="yes" if plan == d["advice"] else "no",
        )
    if stage == "pool":
        counts = {}
        for vote in ["allow", "deny"]:
            states = {0: 0}
            for _, v, letters, epoch in d["reports"]:
                if epoch != d["epoch"] or vote != v:
                    continue
                mask = sum(1 << (ord(x) - 97) for x in letters)
                for used, n in list(states.items()):
                    if not used & mask:
                        states[used | mask] = max(states.get(used | mask, 0), n + 1)
            counts[vote] = max(states.values())
        winners = [v for v, n in counts.items() if n >= 2 and n == max(counts.values())]
        return dict(
            decision=winners[0] if len(winners) == 1 else "hold",
            **{k: str(v) for k, v in counts.items()},
        )
    if stage == "history":
        live = {}
        sequence = []
        for t in range(1, 7):
            for arrival, j, a, src, rev, effect in d["journal"]:
                if (
                    arrival == t
                    and [j, a] == d["target"]
                    and rev > live.get(src, (-1, None))[0]
                ):
                    live[src] = (rev, effect)
            votes = Counter(v for _, v in live.values() if v != "void")
            sequence.append(next(iter(votes)) if len(votes) == 1 else "unknown")
        return dict(
            first=sequence[0],
            mid=sequence[2],
            previous=sequence[4],
            current=sequence[5],
            changes=str(sum(sequence[i] != sequence[i - 1] for i in range(1, 6))),
        )
    return old(p)


def verify(root=ROOT, solver=solve, count=218):
    packets, lock = check()
    keys = json.loads((root / "keys.json").read_text())
    if len(set(map(s.digest, packets))) != count:
        raise ValueError("coverage")
    for p, (k, g, _) in zip(packets, keys, strict=True):
        if s.digest(p) != k or solver(p) != g or parse(s.canonical(g), p) != g:
            raise ValueError(k)
    return packets, keys, lock


def score(root=ROOT, solver=solve, count=218):
    ps, keys, lock = verify(root, solver, count)
    meta = json.loads((root / "astra-panel-status.json").read_text())
    if meta["requests"] != lock["panel"] or meta["n"] != 2 * count:
        raise ValueError("batch")
    runs = [read(root / f"astra-{arm}.jsonl", ps) for arm in ["free", "schema"]]
    result = defaultdict(Counter)
    grouped = defaultdict(dict)
    errors = []
    for p, (k, g, (axis, group, pivot, order)) in zip(ps, keys, strict=True):
        pair = []
        for run in runs:
            stage, r = run[k]
            if p["stage"] != stage or parse(s.canonical(r), p) != r:
                raise ValueError(k)
            pair.append(r)

        def mark(metric, ok):
            c = result[metric]
            c["n"] += 1
            outcomes = [
                "invalid"
                if not r
                else "decline"
                if r == "decline"
                else "right"
                if ok(r)
                else "wrong"
                for r in pair
            ]
            for name, status in zip(["free", "schema"], outcomes):
                c[name + "_" + status] += 1
            c["_to_".join(outcomes)] += 1

        mark(axis, lambda r: r == g)
        if pair != [g, g]:
            errors.append(
                dict(
                    key=k,
                    axis=axis,
                    group=group,
                    pivot=pivot,
                    order=order,
                    gold=g,
                    free=pair[0],
                    schema=pair[1],
                )
            )
        if axis in ("v1", "hard"):
            continue
        for field in g:
            mark(axis + "." + field, lambda r: r[field] == g[field])
        grouped[axis, group][pivot, order] = (g, pair)
    for (axis, _), cells in grouped.items():
        if len(cells) != 4:
            raise ValueError(axis)
        primary = dict(optimise="plan", pool="decision", history="current")[axis]
        for arm, name in enumerate(["free", "schema"]):
            c = result[axis + ".matched"]
            c[name + "_groups"] += 1
            c[name + "_all_four"] += all(g == pair[arm] for g, pair in cells.values())
            for i in range(2):
                c[name + "_both_pivots"] += all(
                    cells[j, i][1][arm] == cells[j, i][0] for j in range(2)
                )
                c[name + "_both_primary"] += all(
                    isinstance(cells[j, i][1][arm], dict)
                    and cells[j, i][1][arm].get(primary) == cells[j, i][0][primary]
                    for j in range(2)
                )
                a, b = [cells[i, j][1][arm] for j in range(2)]
                if all(isinstance(r, dict) and r for r in [a, b]):
                    c[name + "_valid_reversals"] += 1
                    c[name + "_order_changed"] += a != b
    return dict(result), errors


def report(root=ROOT, solver=solve, count=218):
    stats, errors = score(root, solver, count)
    for f, obj in [("scores", stats), ("errors", errors)]:
        (root / f"{f}.json").write_text(json.dumps(obj, indent=2) + "\n")
    for k, v in stats.items():
        if "." not in k or k.endswith("matched"):
            print(k, dict(v))


if __name__ == "__main__":
    report()
