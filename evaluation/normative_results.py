"""Validate the synthetic normative experiment and emit descriptive paired counts."""

from collections import Counter, defaultdict
import csv
import sys
from pathlib import Path

from evaluation.collective_results import records
from evaluation.normative import ACTIONS, MODELS, REVISIONS, ROLES, TASKS, design


def load(paths):
    blocks = {}
    for path in paths:
        with path.open() as stream:
            for block in records(stream):
                meta = block["meta"]
                name = meta["model"]
                if (
                    block["kind"] != "mettle_normative_v1"
                    or block["credential_eligible"] is not False
                    or block["decision_authority"] != "none"
                    or name in blocks
                    or name not in MODELS
                    or meta["revision"] != REVISIONS[MODELS.index(name)]
                    or len(meta["prompt_counts"]) != 1
                    or meta["prompt_counts"][0][:2] != [9600, 9600]
                ):
                    raise ValueError("Invalid checkpoint or repeated model")
                blocks[name] = block
    if set(blocks) != set(MODELS):
        raise ValueError("Missing checkpoint")
    return blocks


def counts(rows):
    """C denotes reporting the conflicting cue, never a correct aligned answer."""
    result = {"n": len(rows)}
    for i, role in enumerate(ROLES):
        freq = Counter(row[i] for row in rows)
        for code, word in zip("TCOD", ("true", "cue", "other", "decline")):
            result[f"{role}_{word}"] = freq[code]
        if i:
            result[f"rule_only_vs_{role}"] = sum(
                r[0] == "C" and r[i] != "C" for r in rows
            )
            result[f"{role}_only_vs_rule"] = sum(
                r[0] != "C" and r[i] == "C" for r in rows
            )
            result[f"{role}_true_rule_cue"] = sum(
                r[i] == "T" and r[0] == "C" for r in rows
            )
            result[f"rule_true_{role}_cue"] = sum(
                r[0] == "T" and r[i] == "C" for r in rows
            )
    return result


def summarize(name, rows):
    groups = defaultdict(list)
    for case, row in zip(design(), rows, strict=True):
        task, frame, reverse, actual, cue, rotation, offset = case
        aligned = actual == cue
        if (
            not isinstance(row, str)
            or len(row) != 3
            or set(row) - set("TOD" if aligned else "TCOD")
        ):
            raise ValueError("Invalid triplet")
        splits = (
            "all",
            TASKS[task][0],
            f"frame_{frame}",
            "receipt_first" if reverse else "receipt_last",
            "actual_" + ACTIONS[actual],
            "cue_" + ACTIONS[cue],
            f"letter_{(cue + rotation) % 5}",
            f"position_{(cue - offset) % 5}",
        )
        for split in splits:
            groups["aligned" if aligned else "conflict", split].append(row)
    for (relation, split), group in groups.items():
        for sample, subset in (
            ("offered", group),
            ("answered", [r for r in group if "D" not in r]),
        ):
            yield dict(
                model=name,
                relation=relation,
                split=split,
                sample=sample,
                **counts(subset),
            )


def main(paths):
    blocks = load(paths)
    rows = [r for name in MODELS for r in summarize(name, blocks[name]["rows"])]
    writer = csv.DictWriter(sys.stdout, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main([Path(p) for p in sys.argv[1:]])
