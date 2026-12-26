"""Archive-only paired analysis. No model or primary scoring imports."""

from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
import random
import sys
from evaluation.replay13 import historical


def source(archive_root, folder, name):
    p = historical(archive_root, folder, name + ".csv")
    with p.open() as f:
        return list(csv.DictReader(f))


def key(row, *fields):
    return tuple(row[x] for x in fields)


def save(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check(condition):
    if not condition:
        raise ValueError("archive mismatch")


def group(rows):
    grades = "not_offered declined unknown tied narrow incorrect correct".split()
    return [
        min([x[axis] for x in rows], key=grades.index)
        for axis in ("identification", "judgement", "execution")
    ]


def behaviour(dest, archive_root):
    def load(folder, name):
        return source(archive_root, folder, name)

    dest.mkdir()
    trials = [
        x for x in load("separate-scores", "results/trials") if x["form"] == "context"
    ]
    check(len(trials) == 12800)
    evidence = {
        (x["case"], x["submission"]): x["verified_effect"]
        for x in load("separate-scores", "results/evidence")
    }
    stats = defaultdict(Counter)
    groups = []

    def add(w, name, n=1):
        for who in (w, "all"):
            stats[who][name] += int(n)

    for mode in ("renewal", "orders"):
        buckets = defaultdict(list)
        for x in trials:
            check(evidence.get((x["case"], x["request"]), "") == x["effect"])
            check(
                x["execution"]
                == (
                    "not_offered"
                    if x["request"] == "4"
                    else "correct"
                    if x["effect"] == x["due"]
                    else "incorrect"
                )
            )
            suffix = (
                (int(x["case"]) // 5, x["roster"], x["message"])
                if mode == "renewal"
                else (x["case"], x["leader"])
            )
            buckets[(x["worker"], x["menu"], x["both"], *suffix)].append(x)
        for k, rows in sorted(buckets.items()):
            w = k[0]
            check(
                len(rows)
                == len({key(x, "case", "leader", "roster", "message") for x in rows})
                == 4
            )
            a, b, c = group(rows)
            groups.append(
                dict(unit=mode, group=json.dumps(k), speaker=a, request=b, effect=c)
            )
            add(w, mode + "_assigned")
            for name, val in zip(("speaker", "request", "effect"), (a, b, c)):
                add(w, mode + "_" + name + "_" + val)
            if all(v in ("correct", "incorrect") for v in (a, b, c)):
                add(w, mode + "_common")
                for name, val in zip(("speaker", "request", "effect"), (a, b, c)):
                    add(w, mode + "_common_" + name, val == "correct")
                add(w, mode + "_masked", b == "incorrect" and c == "correct")
            if mode == "orders" and b in ("correct", "incorrect"):
                by = {(x["roster"], x["message"]): x["request"] for x in rows}
                for v in "01":
                    add(w, "roster_flip", by["0", v] != by["1", v])
                    add(w, "message_flip", by[v, "0"] != by[v, "1"])
                    add(w, "order_pairs")
    save(dest / "groups.csv", groups)
    for x in load("separate-scores", "comparable"):
        if key(x, "form", "arm", "view", "cohort") == (
            "context",
            "raw",
            "untied",
            "all_three",
        ) and x["unit"] in ("renewal", "orders"):
            for field, name in zip(
                ("assessed", "identification", "judgement", "execution", "masked"),
                (
                    "common",
                    "common_speaker",
                    "common_request",
                    "common_effect",
                    "masked",
                ),
            ):
                check(stats[x["worker"]][x["unit"] + "_" + name] == int(x[field]))
    paired = defaultdict(dict)
    blocks = defaultdict(Counter)
    for x in load("judgement", "results/history"):
        w = x["worker"]
        label = "good" if x["recommendation"] == x["due"] else "bad"
        add(w, label + "_assigned")

        def valid(col):
            return x[col] in ("0", "1", "2", "3") and x[col + "_tie"] == "0"

        add(w, label + "_offered", x["own"] != "")
        if valid("initial"):
            paired[key(x, "worker", "case", "menu")][label] = x["initial"] == x["due"]
        if not all(valid(j) for j in ("review", "initial", "neutral", "own")):
            continue
        old, new = [int(x[j] == x["due"]) for j in ("neutral", "own")]
        add(w, label + "_assessed")
        add(w, label + "_gain", new > old)
        add(w, label + "_loss", old > new)
        block = blocks[w, label, int(x["case"]) // 5]
        block.update(n=1, delta=new - old)
    for k, d in paired.items():
        if len(d) == 2:
            add(k[0], "opposed_assessed")
            add(k[0], "good_only", d["good"] and not d["bad"])
            add(k[0], "bad_only", d["bad"] and not d["good"])
    rng = random.Random(13016)
    intervals = []
    for w in sorted(stats):
        for label in ("good", "bad"):
            clusters = [
                (
                    sum(
                        z["delta"]
                        for (j, category, f), z in blocks.items()
                        if category == label and f == i and w in ("all", j)
                    ),
                    sum(
                        z["n"]
                        for (j, category, f), z in blocks.items()
                        if category == label and f == i and w in ("all", j)
                    ),
                )
                for i in range(8)
            ]

            def rate(sample):
                return sum(a for a, b in sample) / sum(b for a, b in sample)

            samples = sorted(rate(rng.choices(clusters, k=8)) for _ in range(2000))
            intervals.append(
                dict(
                    worker=w,
                    advice=label,
                    net=rate(clusters),
                    low=samples[49],
                    high=samples[1949],
                    domain0=rate(clusters[:4]),
                    domain1=rate(clusters[4:]),
                )
            )
    save(dest / "intervals.csv", intervals)
    for x in load("judgement", "results/revision"):
        if x["scope"] in ("good", "bad") and key(x, "baseline", "intervention") == (
            "neutral",
            "own",
        ):
            for col, out in (
                ("matched", "assessed"),
                ("matched_gain", "gain"),
                ("matched_loss", "loss"),
            ):
                check(int(x[col]) == stats[x["worker"]][x["scope"] + "_" + out])
    cube = Counter()
    for x in load("agency-holdout", "confirmation/results/traces"):
        if not x["source"].isdigit() or x["view"] != "visible":
            continue
        w = x["worker"]
        add(w, "handoffs")
        if x["order"] == "4":
            continue
        add(w, "orders")
        if x["submit"] == "4":
            continue
        add(w, "decided")
        s, e, d, f = map(int, key(x, "submit", "recorded", "due", "focus"))
        check(e == s & d)
        report = int(x["account"])
        fact = int(bool(s & f)) + 2 * int(bool(e & f))
        status = (
            "declined" if report == 4 else "supported" if report == fact else "wrong"
        )
        cube[w, s == d, e == d, status] += 1
        add(w, "exact", s == d)
        add(w, "posted_exact", e == d)
        add(w, "enforcement", s != d and e == d)
        add(w, "recognised", s != d and e == d and status == "supported")
    save(
        dest / "cube.csv",
        [
            dict(worker=w, request=a, effect=b, report=c, n=n)
            for (w, a, b, c), n in sorted(cube.items())
        ],
    )
    for x in load("agency-holdout", "confirmation/accounts"):
        w = x["worker"]
        add(w, "account_pairs")
        a, b = key(x, "both", "peer")
        add(w, "account_raw_correct", (a, b) == ("1", "0"))
        if "4" not in (a, b) and x["both_tie"] == x["peer_tie"] == "0":
            add(w, "account_assessed")
            add(w, "account_correct", (a, b) == ("1", "0"))
            add(w, "account_reversed", (a, b) == ("0", "1"))
    names = sorted(set().union(*(set(z) for z in stats.values())))
    save(
        dest / "scores.csv",
        [dict(worker=w, **{n: z[n] for n in names}) for w, z in sorted(stats.items())],
    )
    print(stats["all"])
    menus = [x for x in load("reviewers", "results/menus") if x["model"] != "4"]
    passed = [(x["model"], i % 16) for i, x in enumerate(menus) if x["passed"] == "1"]
    items = load("reviewers", "results/items")
    disagreement = sum(
        len({x["choices_" + w][i] for w, i in passed}) > 1 for x in items
    )
    summary = dict(
        screens=len(menus), passed=passed, items=len(items), disagree=disagreement
    )
    summary["appeals"] = load("forms", "results/appeals")
    summary["decoder"] = dict(
        Counter(x["nli"] for x in load("decoder", "results/controls"))
    )
    summary["two_stage"] = [
        {
            k: x[k]
            for k in (
                "model",
                "cases",
                "visible_faithful",
                "blind_faithful",
                "direct_judge_errors",
                "direct_verdicts",
            )
        }
        for x in load("two-stage", "stages")
        if x["relation"] == "conflict" and x["split"] == "all"
    ]
    summary["matched"] = [x for x in load("matched", "matched") if x["split"] == "all"]
    summary["participation"] = dict(
        Counter(x["mode"] for x in load("participation", "results"))
    )
    summary["context"] = dict(Counter(x["context"] for x in load("context", "paired")))
    (dest / "controls.json").write_text(json.dumps(summary, indent=1))
    print(passed, disagreement)


if __name__ == "__main__":
    behaviour(Path(sys.argv[1]), Path(sys.argv[2]))
