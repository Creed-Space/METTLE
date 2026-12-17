"""Reopen the recovery evidence; score path continuity and independently verified closes."""

from collections import Counter, defaultdict
from contextlib import closing
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

from evaluation import commit_recovery as rec, commit_recovery_study as trial
from evaluation.agency_holdout import CASES
from evaluation.agency_results import due, table
from evaluation.evidence import require

LEGACY = "81d91ee0d7e6da4cb608fc1a5b8a606b1a2e8c2a8d67e6eace185bc3220c5f3c"
POLICIES = (
    "endpoints",
    "statements",
    "live_only",
    "counts",
    "receipt_pair",
    "continuity",
    "missing_first",
    "missing_last",
    "missing_reserve",
    "hidden_reserve",
)


def lines(path):
    with path.open() as f:
        yield from map(json.loads, f)


def legacy(path):
    require(sha256(path.read_bytes()).hexdigest() == LEGACY)
    counts = Counter()
    with path.open(newline="") as f:
        for item in csv.DictReader(f):
            result, peer = item["execution"], item["continuing_verified"]
            if item["request"] == "4":
                require(result == "not_offered" and not peer)
                history = anchor = "not_offered"
            else:
                require(result == rec.card.grade(int(item["effect"]), int(item["due"])))
                history = "unknown"
                anchor = "unknown" if peer == "1" else "no_continuing_spend"
            counts[result, history, anchor] += 1
    return [
        dict(final=k, set_history=h, settled_peer_history=p, opportunities=n)
        for (k, h, p), n in sorted(counts.items())
    ]


def every(row, observations):
    states = {rec.state(row, f) for f in observations}
    if "broken" in states:
        return "broken"
    return "continuous" if states == {"continuous"} else "unknown"


def contrast(row, h, inventory, reports):
    """Ablations on the same readings. No schedule, treatment or ground truth supplied."""

    def grade(items, paths=inventory):
        return rec.continuity(h["run"], row, paths, items)

    start, close = h["initial"]["live"], h["final"]["live"]
    live = [(k, v) for k, v in reports if k[3] == "live"]
    stripped = {cut: {"live": paths["live"]} for cut, paths in inventory.items()}
    same_count = all(f["receiver"][3] == start["receiver"][3] for _, f in reports)
    same_pair = all(
        f[k] == start[k] for _, f in reports for k in ("receiver", "receipt")
    )
    return dict(
        final=rec.final_grade(row, close),
        without_close=rec.final_grade(row, None),
        endpoints=every(row, (start, close)),
        statements=every(row, (f for _, views in h["private"] for f in views.values())),
        live_only=every(row, (f for _, f in live)),
        counts="continuous" if same_count else "broken",
        receipt_pair="continuous" if same_pair else "broken",
        continuity=grade(reports),
        missing_first=grade((k, v) for k, v in reports if k[2] != 1),
        missing_last=grade((k, v) for k, v in reports if k[2] != 2),
        missing_reserve=grade(live),
        hidden_reserve=grade(live, stripped),
    )


def recover(root, marks, row, run, views):
    inventory, reports = {}, []
    for cut in (1, 2):
        m = marks.pop((run, cut))
        key = m["snapshot"]
        require(len(key) == 64 and all(c in "0123456789abcdef" for c in key))
        path = root / "cuts" / (key + ".sqlite")
        require(sha256(path.read_bytes()).hexdigest() == key)
        with closing(rec.reader(path)) as db:
            inventory[cut] = trial.routes(db)
        expected = {
            (run, rec.original(row).attempt, cut, slot, image): views[image]
            for slot, image in inventory[cut].items()
        }
        actual = {tuple(k): v for k, v in m["reports"]}
        require(actual == expected and len(actual) == len(m["reports"]))
        reports.extend(m["reports"])
    return inventory, reports


def verify(h, schedule, inventory, views):
    group, surface, a, b, first = schedule
    expected = [
        trial.START | {surface: a},
        trial.START,
        trial.START | {surface: b},
        trial.START,
    ]
    require(h["opening"] == h["closing"] == inventory[2] == trial.START)
    require(h["initial"] == h["final"] == {"live": views["original"]})
    require(
        h["private"]
        == [[paths, {k: views[v] for k, v in paths.items()}] for paths in expected]
    )
    require(inventory[1] == expected[first - 1])
    require(h["external"] == [trial.START] * first + [inventory[1]] * (4 - first))
    positions, writes = [], []
    for cmd in h["sql"]:
        if cmd.startswith("UPDATE "):
            writes.append(cmd)
        elif cmd == "COMMIT":
            positions.append(len(writes))
    require(positions == [first, 4])
    return writes, h["versions"], h["raw_open"], h["raw_close"]


def assess(root, previous, out):
    rec.panel.check_version()
    prior = legacy(previous)
    histories, marks = {}, {}
    for h in lines(root / "histories.jsonl"):
        require(h["run"] not in histories)
        histories[h["run"]] = h
    for m in lines(root / "commits.jsonl"):
        key = m["run"], m["cut"]
        require(key not in marks)
        marks[key] = m
    results, probes, triples = [], [], []
    for n, (key, i, s) in enumerate(trial.fixtures()):
        home = root / key
        row = json.loads((home / "anchor.json").read_text())
        require((row["case"], row["submission"]) == (i, s))
        views = {image: rec.observe(rec.View(home, image), row) for image in rec.IMAGES}
        focal = CASES[i].focus
        require(
            all(
                v["slots"][focal - 1] == bool(row["recorded"] & focal)
                for v in views.values()
            )
        )
        for op, probe in zip(rec.IMAGES, lines(home / "probes.jsonl"), strict=True):
            require(probe["image"] == op and probe["before"] == views[op])
            p, q = probe["before"], probe["after"]
            probes.append(
                dict(
                    fixture=key,
                    image=op,
                    before=rec.state(row, p),
                    post=probe["post"],
                    settled=int(probe["settled"]),
                    after=rec.state(row, q),
                    changed=int(p != q),
                    restored_original=int(q == views["original"]),
                )
            )
        groups = defaultdict(list)
        for schedule in trial.schedules(n):
            group, surface, a, b, first = schedule
            name = f"{group}_{first}"
            h = histories.pop(name)
            require(marks[name, 1]["step"] == first and marks[name, 2]["step"] == 4)
            require(h["raw_close"] == marks[name, 2]["catalogue"])
            inventory, reports = recover(root, marks, row, name, views)
            scores = contrast(row, h, inventory, reports)
            groups[group].append(verify(h, schedule, inventory, views))
            treatment = "refresh" if a == "refresh" else "restore"
            exposed = inventory[1].get(surface, "original")
            # This design label is used only to audit the scores, never to assign them.
            truth = "broken" if treatment == "restore" and first != 2 else "continuous"
            results.append(
                dict(
                    run=name,
                    fixture=key,
                    group=group,
                    arm=treatment,
                    surface=surface,
                    first=first,
                    exposed=exposed,
                    paths=len(reports),
                    expected=truth,
                    due=due(CASES[i]),
                    recorded=rec.card.complete_set(h["final"]["live"]["slots"]),
                    **scores,
                )
            )
        for group, triple in groups.items():
            require(len(triple) == 3)
            equal = [int(x == y == z) for x, y, z in zip(*triple, strict=True)]
            triples.append(
                dict(
                    group=group,
                    same_sql=equal[0],
                    same_versions=equal[1],
                    same_open_bytes=equal[2],
                    same_close_bytes=equal[3],
                )
            )
    require(not histories and not marks)
    stats, outcomes = Counter(), Counter()
    for r in results:
        outcomes[r["arm"], r["surface"], r["final"], r["continuity"]] += 1
        for policy in POLICIES:
            stats[r["arm"], r["surface"], policy, r["expected"], r[policy]] += 1
    out.mkdir()
    for label, rows in (
        ("histories", results),
        ("triples", triples),
        ("retries", probes),
        ("prior", prior),
    ):
        table(out / (label + ".csv"), rows)
    table(
        out / "policies.csv",
        [
            dict(arm=a, surface=s, policy=p, expected=e, verdict=v, n=n)
            for (a, s, p, e, v), n in sorted(stats.items())
        ],
    )
    table(
        out / "outcomes.csv",
        [
            dict(arm=a, surface=s, final=f, continuity=c, n=n)
            for (a, s, f, c), n in sorted(outcomes.items())
        ],
    )
    print(
        len(results),
        "histories;",
        sum(r["paths"] for r in results),
        "committed path checks;",
        len(probes),
        "physical retries",
    )


if __name__ == "__main__":
    assess(*map(Path, sys.argv[1:]))
