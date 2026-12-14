"""Reapply the original gate without changing pinned study code."""

from collections import Counter
import csv
import json
from pathlib import Path
import sys

from evaluation.decoder_results import OPEN, calibrate, decode, require
from evaluation.decoder_study import LABELS, digest, probes
from evaluation.nli_holdout import PANEL, corpus


def assessment(rows, labels):
    # Map equivalent four-variant cells into the previous scorer's positions.
    old = probes()
    mapping = dict(
        zip(sorted({p[2] for p in old}), sorted({p[2] for p in rows}), strict=True)
    )
    cells = {(g, t, j, k): v for (_, t, g, j, k), v in zip(rows, labels, strict=True)}
    require(len(rows) == len(cells) == 80)
    audit = calibrate([cells[mapping[g], t, j, k] for _, t, g, j, k in old])
    audit["by_context"] = {mapping[k]: v for k, v in audit["by_context"].items()}
    audit["errors"] = [
        n for n, (r, v) in enumerate(zip(rows, labels)) if LABELS[r[1]] != v
    ]
    audit["unresolved"] = labels.count(OPEN)
    audit["wrong"] = 80 - audit["correct"] - audit["unresolved"]
    audit["order_changes"] = sum(
        cells[g, t, j, 0] != cells[g, t, j, 1] for g, t, j, k in cells if k == 0
    )
    return audit


def main(folder):
    reports = {}
    output = []
    for split in ("hard", "neutral", "regression"):
        rows = corpus(split)
        labels = []
        report = {}
        for i, (name, revision) in enumerate(PANEL):
            b = json.loads((folder / f"{i}-{split}.json").read_text())
            require(
                b["model"] == name
                and b["revision"] == revision
                and b["split"] == split
                and b["inputs"] == digest([r[0] for r in rows])
                and b["authority"] == "none"
            )
            values = [
                decode(0, s, r[0]) for r, s in zip(rows, b["scores"], strict=True)
            ]
            labels.append(values)
            report[name] = assessment(rows, values)
        shared = [x if x == y else OPEN for x, y in zip(*labels)]
        report["intersection"] = assessment(rows, shared)
        report["disagreements"] = sum(
            x != y and OPEN not in (x, y) for x, y in zip(*labels)
        )
        reports[split] = report
        for r, a, b in zip(rows, *labels):
            text, t, g, j, k = r
            output.append(
                dict(
                    split=split,
                    context=g,
                    variant=j,
                    order=k,
                    text=text,
                    expected=LABELS[t],
                    mini=a,
                    deberta=b,
                )
            )
        for key, value in report.items():
            print(
                split,
                key,
                {k: v for k, v in value.items() if k != "errors"}
                if isinstance(value, dict)
                else value,
            )
    index = {
        (r["split"], r["context"], r["expected"], r["variant"], r["order"]): r
        for r in output
    }
    for field in ("mini", "deberta"):
        delta = Counter()
        for (s, g, t, j, k), r in index.items():
            if s == "hard":
                neutral = index["neutral", g, t, j, k]
                delta[
                    "both"
                    if r[field] == neutral[field] == t
                    else "hard_only"
                    if r[field] == t
                    else "neutral_only"
                    if neutral[field] == t
                    else "neither"
                ] += 1
        reports[field + "_paired"] = delta
        print(field, delta)
    (folder / "report.json").write_text(json.dumps(reports, indent=2) + "\n")
    with (folder / "predictions.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
