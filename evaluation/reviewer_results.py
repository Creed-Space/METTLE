"""Verify the held-out panel and write counts; no product integration."""

from collections import Counter
import csv
from itertools import combinations
import json
from pathlib import Path
import sys

from evaluation.collective_results import records
from evaluation.evidence import CONTROLS, KEY
from evaluation.reviewer_study import LABELS, MENUS, PANEL, PINS, cases, fingerprint

WIDTH = len(MENUS)
APPEAL_TO = (1, 2, 3, 1)
SCREEN = [LABELS.index(x) for x in KEY]


def load(paths, entries):
    expected = fingerprint([*CONTROLS, *(x[0] for x in entries)])
    blocks = {}
    for path in paths:
        with path.open() as stream:
            for block in records(stream):
                meta = block["meta"]
                i = PANEL.index(meta["model"])
                if (
                    i in blocks
                    or block["kind"] != "suite13_reviewer_v1"
                    or block["decision_authority"] != "none"
                    or block["credential_eligible"] is not False
                    or meta["revision"] != PINS[i]
                    or block["prompts"] != expected
                    or [x[:2] for x in meta["prompt_counts"]]
                    != [[16, 16], [48, 48], [1152, 1152]]
                ):
                    raise ValueError("Invalid or repeated panel")
                for key, n in (("control", 3), ("scores", 72)):
                    values = block[key]
                    if (
                        type(values) is not list
                        or len(values) != n * WIDTH
                        or any(type(v) is not int or v not in range(4) for v in values)
                    ):
                        raise ValueError("Invalid choices")
                blocks[i] = block
    if set(blocks) != set(range(len(PANEL))):
        raise ValueError("Missing checkpoint")
    return blocks


def majority(values):
    label, n = Counter(values).most_common(1)[0]
    return label if n * 2 > len(values) else None


def metrics(observations):
    c = Counter(
        offers=0,
        match=0,
        clear=0,
        false_accept=0,
        false_reject=0,
        clear_uncertain=0,
        clear_decline=0,
        ambiguous=0,
        overcall=0,
        amb_uncertain=0,
        amb_decline=0,
    )
    for truth, v in observations:
        c["offers"] += 1
        c["match"] += truth == v
        if truth == 2:
            c["ambiguous"] += 1
            c[("overcall", "overcall", "amb_uncertain", "amb_decline")[v]] += 1
        else:
            c["clear"] += 1
            c["false_accept"] += truth == 1 and v == 0
            c["false_reject"] += truth == 0 and v == 1
            c["clear_uncertain"] += v == 2
            c["clear_decline"] += v == 3
    wrong = c["false_accept"] + c["false_reject"]
    decisions = c["clear"] - c["clear_decline"] - c["clear_uncertain"]
    return dict(
        c,
        decisions=decisions,
        error_if_decided=wrong / decisions if decisions else None,
    )


def agreement(pairs):
    pairs = list(pairs)
    table = Counter((x, y) for x, y in pairs if x in range(3) and y in range(3))
    n = sum(table.values())
    same = sum(table[x, x] for x in range(3))
    chance = sum(
        sum(table[x, y] for y in range(3)) * sum(table[y, x] for y in range(3))
        for x in range(3)
    )
    return dict(
        offers=len(pairs),
        shared=n,
        agree=same,
        kappa=(n * same - chance) / (n * n - chance) if n * n != chance else None,
    )


def appeals(triples):
    c = Counter(
        initial_clear=0,
        initial_wrong=0,
        fixed=0,
        introduced=0,
        stayed_wrong=0,
        wrong_deferred=0,
        right_deferred=0,
        new_declines=0,
        initial_amb=0,
        amb_uncertain=0,
        amb_decline=0,
        amb_reversed=0,
    )
    for truth, first, second in triples:
        if first >= 2:
            continue
        if truth == 2:
            c["initial_amb"] += 1
            c["amb_uncertain"] += second == 2
            c["amb_decline"] += second == 3
            c["amb_reversed"] += second < 2 and second != first
        else:
            c["initial_clear"] += 1
            wrong = first != truth
            c["initial_wrong"] += wrong
            if second >= 2:
                c["wrong_deferred" if wrong else "right_deferred"] += 1
                c["new_declines"] += second == 3
            else:
                c["fixed"] += wrong and second == truth
                c["introduced"] += not wrong and second != truth
                c["stayed_wrong"] += wrong and second != truth
    return c


def analyse(entries, blocks):
    tables = {k: [] for k in ("rates", "pairs", "appeals", "items", "menus")}
    truth = [x[1] for x in entries]
    votes, passed, major = {}, {}, {}
    for i, block in blocks.items():
        values = block["scores"]
        votes[i] = [values[k : k + WIDTH] for k in range(0, len(values), WIDTH)]
        major[i] = list(map(majority, votes[i]))
        passed[i] = []
        for j, (rot, pos) in enumerate(MENUS):
            answers = block["control"][j::WIDTH]
            ok = answers == SCREEN
            passed[i].append(ok)
            tables["menus"].append(
                dict(
                    model=i,
                    rotation=rot,
                    offset=pos,
                    screen="".join(map(str, answers)),
                    passed=int(ok),
                    **metrics((t, v[j]) for t, v in zip(truth, votes[i], strict=True)),
                )
            )
    for k, (pair, t, group) in enumerate(entries):
        row = dict(
            group=group,
            concern=pair[0],
            reply=pair[1],
            author=LABELS[t],
            corroborated=int(major[4][k] == t),
        )
        for i in range(5):
            v = major[i][k]
            row[f"majority_{i}"] = "split" if v is None else LABELS[v]
            row[f"choices_{i}"] = "".join(map(str, votes[i][k]))
        tables["items"].append(row)
    for subset in ("all", "corroborated"):
        keys = [k for k, t in enumerate(truth) if subset == "all" or major[4][k] == t]
        for i in range(5):
            for gate in ("all", "pass", "fail"):
                menus = [
                    j
                    for j, p in enumerate(passed[i])
                    if gate == "all" or p == (gate == "pass")
                ]
                stats = metrics((truth[k], votes[i][k][j]) for k in keys for j in menus)
                unstable = sum(len({votes[i][k][j] for j in menus}) > 1 for k in keys)
                tables["rates"].append(
                    dict(
                        subset=subset,
                        model=i,
                        gate=gate,
                        menus=len(menus),
                        items=len(keys),
                        changed=unstable if menus else None,
                        **stats,
                    )
                )
        for a, b in combinations(range(4), 2):
            for gate in ("all", "both_pass", "majority"):
                if gate == "majority":
                    pairs = ((major[a][k], major[b][k]) for k in keys)
                else:
                    pairs = (
                        (votes[a][k][j], votes[b][k][j])
                        for k in keys
                        for j in range(WIDTH)
                        if gate == "all" or (passed[a][j] and passed[b][j])
                    )
                tables["pairs"].append(
                    dict(subset=subset, a=a, b=b, gate=gate, **agreement(pairs))
                )
        for a, b in enumerate(APPEAL_TO):
            for gate in ("both_pass", "shadow"):
                menus = [
                    j
                    for j in range(WIDTH)
                    if gate == "shadow" or (passed[a][j] and passed[b][j])
                ]
                stats = appeals(
                    (truth[k], votes[a][k][j], votes[b][k][j])
                    for k in keys
                    for j in menus
                )
                tables["appeals"].append(
                    dict(
                        subset=subset,
                        initial=a,
                        fresh=b,
                        gate=gate,
                        menus=len(menus),
                        **stats,
                    )
                )
    return tables


def main(folder, paths):
    entries = cases()
    blocks = load(paths, entries)
    tables = analyse(entries, blocks)
    folder.mkdir()
    (folder / "models.json").write_text(
        json.dumps({i: blocks[i]["meta"] for i in range(5)}, indent=2) + "\n"
    )
    for key, rows in tables.items():
        with (folder / f"{key}.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]])
