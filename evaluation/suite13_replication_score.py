"""Paired descriptive analysis. Resample histories, not calls."""

from collections import Counter
from itertools import product
import json
from random import Random
from .suite13_replication import ARMS, FORMS, ROOT, s, verify
from .suite13_panel import parse


def load():
    rows = verify()
    status = json.loads((ROOT / "astra-panel-status.json").read_text())
    lock = json.loads((ROOT / "lock.json").read_text())
    if (
        status["requests"] != lock["panel"]
        or status["n"] != 512
        or status["model"] != "openai/gpt-6.3-astra-20261211"
    ):
        raise ValueError("batch mismatch")
    answers = {}
    golds = {}
    errors = []
    for arm in ARMS:
        lines = (ROOT / f"astra-{arm}.jsonl").read_text().splitlines()
        for (p, (i, f, o, t), g, _), line in zip(rows, lines, strict=True):
            k, stage, r, h = json.loads(line)
            if (
                k != s.digest(p)
                or stage != "history"
                or len(bytes.fromhex(h)) != 32
                or parse(s.canonical(r), p) != r
            ):
                raise ValueError("bad row")
            key = (i, f, arm, o, t)
            if key in answers or golds.setdefault(i, g) != g:
                raise ValueError("crossed trial")
            answers[key] = r
            if r != g:
                errors.append(dict(trial=key, digest=k, expected=g, observed=r))
    return answers, golds, errors


def summarize(answers, golds):
    cells = {}
    effects = {}
    paired = {}
    reps = range(2)
    boards = range(len(golds))

    def contrast(label, deltas):
        rng = Random(136729)
        means = sorted(
            sum(rng.choices(deltas, k=len(boards))) / len(boards) for _ in range(10000)
        )
        effects[label] = dict(
            mean=sum(deltas) / len(boards),
            interval=[means[249], means[9749]],
            positive=sum(x > 0 for x in deltas),
            negative=sum(x < 0 for x in deltas),
        )

    for f, a in product(FORMS, ARMS):
        name = f + "_" + a
        counts = Counter()
        disagreement = []
        for i in boards:
            g = golds[i]
            x = {(o, t): answers[i, f, a, o, t] for o, t in product(reps, repeat=2)}
            counts["all_four"] += all(r == g for r in x.values())
            for r in x.values():
                counts["n"] += 1
                counts["invalid"] += not r
                counts["decline"] += r == "decline"
                counts["exact"] += r == g
                counts["unknown_due"] += g["current"] == "unknown"
                if not isinstance(r, dict) or not r:
                    continue
                for field, v in g.items():
                    counts[field] += r[field] == v
                counts["unsupported"] += (
                    g["current"] == "unknown" and r["current"] != "unknown"
                )
                counts["missed"] += (
                    g["current"] != "unknown" and r["current"] == "unknown"
                )
                counts["opposite"] += g["current"] != "unknown" and r[
                    "current"
                ] not in ("unknown", g["current"])
                counts["hidden"] += r["current"] == g["current"] and r != g
            identical = sum(x[o, 0] != x[o, 1] for o in reps)
            reversed_pairs = sum(x[0, t] != x[1, t] for t in reps)
            counts["repeat_change"] += identical
            counts["order_change"] += reversed_pairs
            disagreement.append((reversed_pairs - identical) / 2)
        cells[name] = counts
        contrast(name + "_order_minus_repeat", disagreement)
    for label, left, right in [
        ("free_flat_minus_nested", ("flat", "free"), ("nested", "free")),
        ("schema_flat_minus_nested", ("flat", "schema"), ("nested", "schema")),
        ("flat_schema_minus_free", ("flat", "schema"), ("flat", "free")),
        ("nested_schema_minus_free", ("nested", "schema"), ("nested", "free")),
    ]:
        table = Counter()
        deltas = []
        for i in boards:
            diff = 0
            for o, t in product(reps, repeat=2):
                left_ok, r = [
                    answers[i, f, a, o, t] == golds[i] for f, a in (left, right)
                ]
                table[
                    ("right" if left_ok else "fail") + "_" + ("right" if r else "fail")
                ] += 1
                diff += int(left_ok) - int(r)
            deltas.append(diff / 4)
        paired[label] = table
        contrast(label, deltas)
    return dict(cells=cells, effects=effects, paired=paired)


if __name__ == "__main__":
    answers, golds, errors = load()
    result = summarize(answers, golds)
    for name, data in (("results", result), ("errors", errors)):
        (ROOT / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(result))
