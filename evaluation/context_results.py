"""Recount locked panels and retain each paired decision."""

from collections import Counter
import csv
import json
from pathlib import Path
import sys

from evaluation.attribution_results import read, summary
from evaluation.context_study import GROUPS, SLOTS, cases, corpus
from evaluation.decoder_results import LABELS, OPEN, require


def counts(rows, votes):
    c = Counter()
    for (_, t, *_), v in zip(rows, votes, strict=True):
        if v == OPEN:
            c["unresolved"] += 1
        elif v == LABELS[t]:
            c["correct"] += 1
        else:
            c["wrong"] += 1
        if v == "decline":
            c["real_decline" if t == 3 else "false_decline"] += 1
    return {
        k: c[k]
        for k in ("correct", "wrong", "unresolved", "false_decline", "real_decline")
    }


def main(folder):
    table = [
        dict(
            seal=seal,
            context=g,
            wording=j,
            order=k,
            expected=LABELS[t],
            original=json.dumps(pair),
        )
        for pair, seal, t, g, j, k in cases()
    ]
    result = {}
    for slot, arm in SLOTS.items():
        rows = corpus(slot)
        mini, deb = [read(folder, i, slot, rows) for i in range(2)]
        both = [x if x == y else OPEN for x, y in zip(mini, deb, strict=True)]
        result[arm] = {}
        for name, votes in (("mini", mini), ("deberta", deb), ("both", both)):
            s = summary(rows, votes)
            require(counts(rows, votes) == {k: s[k] for k in counts(rows, votes)})
            s["groups"] = {}
            for g in GROUPS:
                pairs = [(r, v) for r, v in zip(rows, votes, strict=True) if r[2] == g]
                s["groups"][g] = counts(*zip(*pairs, strict=True))
            if arm == "bound":
                s["unsupported"] = sum(
                    v != OPEN
                    for r, v in zip(rows, votes, strict=True)
                    if r[2] in ("adoption", "choice")
                )
            for row, v in zip(table, votes, strict=True):
                row[arm + "_" + name] = v
            result[arm][name] = s
    with (folder / "paired.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    (folder / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
