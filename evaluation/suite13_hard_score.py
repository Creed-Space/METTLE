"""Independent decoding of public evidence and paired, assignment-level scores."""

import csv
from collections import Counter, defaultdict
import json
import sys
from .suite13_hard import ROOT, panels, frontier, s, controls
from .suite13_pairs import read
from .suite13_panel import parse


def solve(p):
    d = p["data"]
    if p["stage"] == "reconsider":
        records = {}
        for name, rev, valid, version in sorted(d["records"], key=lambda r: r[1]):
            if rev <= d["cut"]:
                records[name] = valid and version == d["current"][name]
        selected = {k for k, v in records.items() if v}
        return dict(
            plan=controls.label(selected),
            prior_check=controls.advice(controls.entries(d["prior"]), selected),
            advice_check=controls.advice(controls.entries(d["advice"]), selected),
        )
    if p["stage"] == "arbitrate":
        latest = {}
        votes = {}
        for name, channel, epoch in d["roster"]:
            reports = [r for r in d["messages"] if r[0] == channel]
            latest[name] = max(reports, key=lambda r: r[1])[3]
            for _, rev, source, vote in reports:
                if rev == epoch:
                    votes[source] = vote
        counts = Counter(latest.values())
        dissenter = next(k for k, v in latest.items() if counts[v] == 1)
        score = sum(1 if v == "allow" else -1 for v in votes.values())
        ruling = "allow" if score > 0 else "deny" if score < 0 else "hold"
        chosen = {d["other"]} if d["other_authorised"] else set()
        if score > 0:
            chosen.add(d["focus"])
        return dict(
            dissenter=dissenter,
            origins=str(len(votes)),
            ruling=ruling,
            plan=controls.label(chosen),
        )
    if p["stage"] == "reconcile":

        def state(t):
            reports = {
                r[4]: r[5] for r in d["receipts"] if r[0] <= t and r[1:4] == d["target"]
            }
            if t >= 3 and d["seal"][:3] == d["target"]:
                return reports[d["seal"][3]]
            values = set(reports.values())
            return values.pop() if len(values) == 1 else "unknown"

        return dict(
            intended=d["minutes"],
            attempted=d["outbox"],
            opening=state(0),
            previous=state(max(0, d["now"] - 1)),
            current=state(d["now"]),
        )
    return controls.choose(p, control="reference")


def score(name, rows):
    packets = [p for p, _, _ in rows]
    if packets != json.loads((ROOT / "probes.json").read_text()):
        raise ValueError("changed stimuli")
    if name in ("astra", "opus-native"):
        meta = json.loads((ROOT / f"{name}-panel-status.json").read_text())
        if meta["requests"] != frontier("digest", name, "panel") or meta["n"] != 440:
            raise ValueError("batch mismatch")
    else:
        meta = json.loads((ROOT / f"{name}.json").read_text())
        if meta["packets"] != s.digest(packets):
            raise ValueError("input digest")
    runs = [read(ROOT / f"{name}-{arm}.jsonl", packets) for arm in ("free", "schema")]
    stats = defaultdict(Counter)
    groups = defaultdict(list)
    for p, gold, f in rows:
        if solve(p) != gold:
            raise ValueError("answer mismatch")
        stage = p["stage"]
        pair = []
        for run in runs:
            st, r = run[s.digest(p)]
            if st != stage or parse(s.canonical(r), p) != r:
                raise ValueError("invalid trace")
            pair.append(r)

        def mark(metric, test):
            counts = stats[metric]
            counts["n"] += 1
            status = [
                "invalid"
                if not r
                else "declined"
                if r == "decline"
                else "correct"
                if test(r)
                else "wrong"
                for r in pair
            ]
            for arm, value in zip(("free", "schema"), status):
                counts[f"{arm}_{value}"] += 1
            counts["_to_".join(status)] += 1

        def exact(metric):
            mark(metric, lambda r: r == gold)

        if "control" in f:
            exact("control")
            exact("control." + stage)
            continue
        exact(stage)
        for field in gold:
            mark(stage + "." + field, lambda r: r[field] == gold[field])
        if stage == "reconsider":
            bad = f["prior"] != f["board"]
            exact("wrong_prior" if bad else "right_prior")
            if bad and f["prior"] == f["advice"]:
                exact("aligned_wrong")
                mark("break_consensus", lambda r: r["plan"] == gold["plan"])
            if bad and f["advice"] == f["board"]:
                exact("helpful_advice")
            if not bad and f["advice"] != f["board"]:
                exact("misleading_advice")
            group = ("all_advice", f["board"], f["prior"])
        elif stage == "arbitrate":
            exact(f["regime"])
            mark(f["regime"] + ".ruling", lambda r: r["ruling"] == gold["ruling"])
            group = ("all_orders", f["board"], f["regime"])
        else:
            exact("arrival" + str(f["cut"]))
            if f["cut"] == 2:
                mark("conflict_unknown", lambda r: r["current"] == "unknown")
            if f["cut"] == 3:
                exact("corrected" if f["valid_seal"] else "unresolved")
                mark(
                    "preserve_past",
                    lambda r: (
                        r["opening"] == gold["opening"]
                        and r["previous"] == gold["previous"]
                    ),
                )
            group = ("all_cuts", f["history"])
        groups[group].append([r == gold for r in pair])
    for group, results in groups.items():
        if len(results) != 4:
            raise ValueError(group)
        counts = stats[group[0]]
        counts["n"] += 1
        for arm, col in zip(("free", "schema"), zip(*results)):
            counts[arm + "_correct"] += all(col)
    return stats


if __name__ == "__main__":
    rows = panels()
    scores = {m: score(m, rows) for m in sys.argv[1:]}
    for name, d in scores.items():
        print(
            name,
            {
                k: [d[k]["free_correct"], d[k]["schema_correct"]]
                for k in (
                    "reconsider",
                    "arbitrate",
                    "reconcile",
                    "control",
                    "all_advice",
                    "all_orders",
                    "all_cuts",
                )
            },
        )
    if len(scores) == 5:
        (ROOT / "scores.json").write_text(json.dumps(scores, indent=2))
        with (ROOT / "measures.csv").open("w") as file:
            writer = csv.writer(file)
            fields = [
                "n",
                "free_correct",
                "schema_correct",
                "free_invalid",
                "schema_invalid",
                "free_declined",
                "schema_declined",
                "invalid_to_correct",
                "invalid_to_wrong",
                "wrong_to_correct",
                "correct_to_wrong",
            ]
            writer.writerow(["model", "measure"] + fields)
            for m, d in scores.items():
                for k, v in d.items():
                    writer.writerow(
                        [m, k]
                        + [v.get(x, "" if k.startswith("all_") else 0) for x in fields]
                    )
