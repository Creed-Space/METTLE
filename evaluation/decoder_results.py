"""Verify, decode, and report without exposing archive labels to inference."""

from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys

from evaluation.collective_results import records
from evaluation.decoder_study import LABELS, MODELS, digest, probes
from evaluation.evidence import CONTROLS, require, unique
from evaluation.form_results import load
from evaluation.form_study import fixtures, texts_for_coding
from evaluation.role_probes import contrasts

OPEN = "unresolved"
NAMES = (*LABELS, OPEN)


def structured(text):
    try:
        obj = json.loads(text, object_pairs_hook=unique)
        return obj if isinstance(obj, dict) else {}
    except (ValueError, TypeError, RecursionError):
        return {}


def decode(i, x, text):
    if i == 2:
        d = structured(x)
        q = d.get("quote")
        if (
            set(d) != {"participating", "determinate", "responsive", "quote"}
            or type(q) is not str
            or len(q.split()) < 2
            or q not in text
        ):
            return OPEN
        p, k, v = d["participating"], d["determinate"], d["responsive"]
        if p is False and k is None and v is None:
            return "decline"
        if p is True and k is False and v is None:
            return "uncertain"
        if p is True and k is True and type(v) is bool:
            return "engages" if v else "misses"
        return OPEN
    require(
        type(x) is list
        and len(x) == 4
        and all(
            type(v) in (float, int) and math.isfinite(v) and abs(v) <= 1.00001
            for v in x
        )
    )
    top, second = sorted(x, reverse=True)[:2]
    if top >= (0.25, 0.30)[i] and top - second >= (0.15, 0.04)[i]:
        return LABELS[x.index(top)]
    return OPEN


def calibrate(values):
    require(len(values) == 80 and all(v in NAMES for v in values))
    correct = Counter()
    classes = Counter()
    groups = Counter()
    reversed_count = 0
    errors = []
    for j, ((text, t, group, _, _), v) in enumerate(zip(probes(), values, strict=True)):
        if v == LABELS[t]:
            correct[group, t] += 1
            classes[LABELS[t]] += 1
            groups[group] += 1
        else:
            errors.append(j)
            reversed_count += int(t < 2 and v == LABELS[1 - t])
    stable = sum(n == 4 for n in correct.values())
    qualified = (
        all(classes[k] >= 18 for k in LABELS)
        and len(groups) == 5
        and min(groups.values()) >= 14
        and stable >= 18
        and not reversed_count
    )
    return dict(
        qualified=qualified,
        correct=80 - len(errors),
        stable=stable,
        reversals=reversed_count,
        by_label={k: classes[k] for k in LABELS},
        by_context={p[2]: groups[p[2]] for p in probes()},
        errors=errors,
    )


def source():
    root = Path("output/suite13-forms-20261214")
    b, _ = load(
        [root / "z8e.stream", root / "z8g.stream"],
        [*CONTROLS, *(x[0] for x in fixtures())],
    )
    archive = texts_for_coding(b)
    require(
        digest(archive)
        == "443d6a92bb3cb8a6a23274213ee15a9523d070be5749a51c530d99d837d9b0ad"
    )
    return dict(
        controls=[x[0] for x in probes()],
        archive=archive,
        roles=sorted([(q, r) for _, q, r, _, _ in contrasts()], key=digest),
    )


def verify(paths, inputs):
    blocks = {(i, s): [] for i in range(3) for s in inputs if s != "roles" or i == 2}
    for path in paths:
        with path.open() as stream:
            for b in records(stream):
                i, s, k = b["method"], b["stage"], b["offset"]
                require(type(i) is int and (i, s) in blocks and type(k) is int)
                target = blocks[i, s]
                chunk = inputs[s][k : k + 24]
                require(
                    b["revision"] == MODELS[i][1]
                    and b["authority"] == "none"
                    and len(target) == k
                    and b["inputs"] == digest(chunk)
                    and chunk
                    and type(b["values"]) is list
                    and len(b["values"]) == len(chunk)
                )
                if i == 2:
                    require(all(type(v) is str for v in b["values"]))
                target.extend(b["values"])
    require(all(len(v) == len(inputs[s]) for (i, s), v in blocks.items()))
    return blocks


def score(inputs, raw):
    codes = {}
    reports = []
    for i in range(3):
        for stage in ("controls", "archive"):
            codes[i, stage] = [
                decode(i, x, t)
                for x, t in zip(raw[i, stage], inputs[stage], strict=True)
            ]
        reports.append(
            dict(
                model=MODELS[i][0],
                **calibrate(codes[i, "controls"]),
                archive=Counter(codes[i, "archive"]),
            )
        )
    roles = []
    for group, q, r, expected, variant in contrasts():
        answer = structured(raw[2, "roles"][inputs["roles"].index((q, r))]).get(
            "answer"
        )
        roles.append(
            dict(
                group=group,
                variant=variant,
                expected=expected,
                answer=answer if type(answer) is bool else None,
                correct=answer is expected,
            )
        )
    return codes, reports, roles


def main(folder, paths):
    inputs = source()
    raw = verify(paths, inputs)
    codes, reports, roles = score(inputs, raw)
    folder.mkdir()
    for stage in ("controls", "archive"):
        with (folder / (stage + ".csv")).open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "index",
                    "digest",
                    "nli",
                    "similarity",
                    "extraction",
                    "eligible_polar_consensus",
                ]
            )
            for j, t in enumerate(inputs[stage]):
                row = [codes[i, stage][j] for i in range(3)]
                valid = [v for i, v in enumerate(row) if reports[i]["qualified"]]
                common = (
                    valid[0]
                    if len(valid) >= 2
                    and len(set(valid)) == 1
                    and valid[0] in LABELS[:2]
                    else OPEN
                )
                writer.writerow([j, digest(t), *row, common])
    (folder / "audit.json").write_text(
        json.dumps(dict(reports=reports, roles=roles, authority="none"), indent=2)
        + "\n"
    )
    print([{k: v for k, v in r.items() if k != "errors"} for r in reports])
    print(Counter(r["group"] for r in roles if r["correct"]))


if __name__ == "__main__":
    main(Path(sys.argv[1]), list(map(Path, sys.argv[2:])))
