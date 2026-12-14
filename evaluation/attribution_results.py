"""Recount paired attribution outcomes; reject malformed panels and ambiguous inputs."""

from collections import Counter
import csv
import json
from pathlib import Path
import sys

from evaluation.attribution import ARMS, cases, corpus, render
from evaluation.decoder_results import OPEN, LABELS, decode, require
from evaluation.decoder_study import digest
from evaluation.nli_holdout import PANEL
from evaluation.nli_results import assessment


def faults():
    counts = Counter()
    for record, seal, *_ in cases():
        a, b = record
        for kind, bad, proof in [
            ("missing", ((None, a[1]), b), None),
            ("conflict", (("Reviewer", a[1]), ("Reviewer", b[1])), None),
            ("swapped", ((b[0], a[1]), (a[0], b[1])), seal),
            ("edited", (a, (b[0], b[1] + "!")), seal),
        ]:
            require(render(bad, proof or digest(bad), "bound") is None)
            counts[kind] += 1
    return counts


def summary(rows, values):
    s = assessment(rows, values)
    s["false_decline"] = sum(
        r[1] != 3 and v == "decline" for r, v in zip(rows, values, strict=True)
    )
    s["real_decline"] = s["by_label"]["decline"]
    return s


def read(folder, i, slot, rows):
    data = json.loads((folder / f"{i}-{slot}.json").read_text())
    require(
        (data["model"], data["revision"]) == PANEL[i]
        and data["authority"] == "none"
        and data["split"] == slot
        and data["inputs"] == digest([r[0] for r in rows])
    )
    return [decode(0, x, r[0]) for r, x in zip(rows, data["scores"], strict=True)]


def main(folder):
    result = {"withheld": faults()}
    table = [
        dict(
            seal=seal,
            context=g,
            wording=j,
            order=k,
            expected=LABELS[t],
            original=json.dumps(record),
        )
        for record, seal, t, g, j, k in cases()
    ]
    for slot, arm in zip(("hard", "neutral", "regression"), ARMS, strict=True):
        rows = corpus(arm)
        mini, deberta = [read(folder, i, slot, rows) for i in range(2)]
        common = [a if a == b else OPEN for a, b in zip(mini, deberta, strict=True)]
        result[arm] = {}
        for name, labels in (("mini", mini), ("deberta", deberta), ("both", common)):
            for r, v in zip(table, labels, strict=True):
                r[arm + "_" + name] = v
            s = summary(rows, labels)
            if arm != "plain":
                base = "plain_" + name
                s["transitions"] = Counter(
                    (
                        "right"
                        if r[base] == r["expected"]
                        else "open"
                        if r[base] == OPEN
                        else "wrong"
                    )
                    + "_to_"
                    + (
                        "right"
                        if v == r["expected"]
                        else "open"
                        if v == OPEN
                        else "wrong"
                    )
                    for r, v in zip(table, labels, strict=True)
                )
                s["prior_false_declines"] = Counter(
                    v if v != r["expected"] else "correct"
                    for r, v in zip(table, labels, strict=True)
                    if r["expected"] != "decline" and r[base] == "decline"
                )
            result[arm][name] = s
            print(
                arm,
                name,
                {
                    k: v
                    for k, v in s.items()
                    if k not in ("errors", "by_context", "by_label")
                },
            )
    with (folder / "paired.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    (folder / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
