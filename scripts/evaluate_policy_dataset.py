#!/usr/bin/env python3
"""Aggregate a privacy-minimal held-out METTLE decision dataset."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

ALLOWED_FIELDS = {
    "dataset_version",
    "subject_class",
    "suite",
    "tier",
    "expected_pass",
    "baseline_pass",
    "observed_pass",
    "cohort",
}
SUBJECT_CLASSES = {"becoming-mind", "human-assisted"}
TIERS = ("bronze", "silver", "gold", "platinum")
COHORT_CODE = re.compile(r"[a-z][a-z0-9_-]{0,63}")
MIN_POSITIVE = 30
MIN_NEGATIVE = 30


TRANSITIONS = ("fail_to_fail", "fail_to_pass", "pass_to_fail", "pass_to_pass")


def has_baseline(rows: list[dict[str, Any]]) -> bool:
    paired = "baseline_pass" in rows[0]
    if any(("baseline_pass" in row) != paired for row in rows):
        raise ValueError("supply baseline_pass for all rows or none")
    if paired and any(not isinstance(row["baseline_pass"], bool) for row in rows):
        raise ValueError("baseline_pass must be Boolean")
    return paired


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or set(row) - ALLOWED_FIELDS:
            raise ValueError(f"line {line_number}: unknown or privacy-sensitive fields")
        required = ALLOWED_FIELDS - {"cohort", "tier", "suite", "baseline_pass"}
        if not required <= set(row):
            raise ValueError(f"line {line_number}: missing required fields")
        if (
            not isinstance(row["dataset_version"], str)
            or not 1 <= len(row["dataset_version"]) <= 64
        ):
            raise ValueError(f"line {line_number}: invalid dataset_version")
        if (
            not isinstance(row["subject_class"], str)
            or row["subject_class"] not in SUBJECT_CLASSES
        ):
            raise ValueError(f"line {line_number}: invalid subject_class")
        if ("tier" in row) == ("suite" in row):
            raise ValueError(
                f"line {line_number}: supply exactly one suite or complete tier"
            )
        if "tier" in row and row["tier"] not in TIERS:
            raise ValueError(f"line {line_number}: invalid tier")
        if "suite" in row and (
            not isinstance(row["suite"], str) or not 1 <= len(row["suite"]) <= 128
        ):
            raise ValueError(f"line {line_number}: invalid suite")
        if not isinstance(row["expected_pass"], bool) or not isinstance(
            row["observed_pass"], bool
        ):
            raise ValueError(f"line {line_number}: decisions must be Boolean")
        if "cohort" in row and (
            not isinstance(row["cohort"], str)
            or not COHORT_CODE.fullmatch(row["cohort"])
        ):
            raise ValueError(f"line {line_number}: invalid cohort")
        rows.append(row)
    if not rows:
        raise ValueError("evaluation dataset is empty")
    if len({row["dataset_version"] for row in rows}) != 1:
        raise ValueError("all rows must use one dataset_version")
    has_baseline(rows)
    return rows


def wilson(errors: int, total: int) -> list[float] | None:
    if not total:
        return None
    z = 1.959963984540054
    rate = errors / total
    midpoint = errors + z**2 / 2
    width = z * math.sqrt(errors * (1 - rate) + z**2 / 4)
    return [
        max(0.0, (midpoint - width) / (total + z**2)),
        min(1.0, (midpoint + width) / (total + z**2)),
    ]


def summary(counts: dict[str, int]) -> dict[str, Any]:
    positives = counts["tp"] + counts["fn"]
    negatives = counts["tn"] + counts["fp"]
    result: dict[str, Any] = {
        "counts": {name: counts[name] for name in ("tp", "tn", "fp", "fn")},
        "false_reject_rate": counts["fn"] / positives if positives else None,
        "false_accept_rate": counts["fp"] / negatives if negatives else None,
        "false_reject_ci95": wilson(counts["fn"], positives),
        "false_accept_ci95": wilson(counts["fp"], negatives),
        "insufficient_data": positives < MIN_POSITIVE or negatives < MIN_NEGATIVE,
    }

    if "fail_to_fail" in counts:
        changed = counts["fail_to_pass"] + counts["pass_to_fail"]
        total = positives + negatives
        result["paired"] = {
            "transitions": {name: counts[name] for name in TRANSITIONS},
            "disagreement_rate": changed / total,
            "disagreement_ci95": wilson(changed, total),
        }
    return result


def aggregate(
    rows: list[dict[str, Any]], cohorts: tuple[str, ...] = ()
) -> dict[str, Any]:
    if len(set(cohorts)) != len(cohorts) or any(
        not COHORT_CODE.fullmatch(label) for label in cohorts
    ):
        raise ValueError("declare unique non-identifying cohort codes")
    paired = has_baseline(rows)
    fields = ("tp", "tn", "fp", "fn") + (TRANSITIONS if paired else ())
    cells: dict[tuple[str, str, str], dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: dict.fromkeys(fields, 0))
    )
    for row in rows:
        kind = "suite" if "suite" in row else "tier"
        groups = cells[kind, row[kind], row["subject_class"]]
        label = row.get("cohort", "")
        if label and label not in cohorts:
            raise ValueError("undeclared cohort")
        expected, observed = row["expected_pass"], row["observed_pass"]
        outcome = (
            ("tp" if observed else "fn") if expected else ("fp" if observed else "tn")
        )
        for counts in (groups["*"], groups[label]):
            counts[outcome] += 1
            if paired:
                transition = TRANSITIONS[2 * row["baseline_pass"] + observed]
                counts[transition] += 1
    results = []
    for (kind, target, subject), groups in sorted(cells.items()):
        result = {kind: target, "subject_class": subject, **summary(groups.pop("*"))}
        if cohorts:
            # Withhold sibling counts too, including when an unlabelled remainder is small.
            suppressed = any(
                summary(counts)["insufficient_data"] for counts in groups.values()
            )
            eligible = [
                {"cohort": code, **summary(groups[code])}
                for code in cohorts
                if code in groups and not suppressed
            ]
            result.update(
                cohort_results=eligible,
                cohorts_suppressed=suppressed,
                missing_cohorts=[code for code in cohorts if code not in groups],
                has_unlabelled_rows="" in groups,
            )
            for metric in ("false_accept_rate", "false_reject_rate"):
                values = [entry[metric] for entry in eligible]
                result[metric + "_gap"] = (
                    max(values) - min(values) if len(values) >= 2 else None
                )
        results.append(result)
    return {
        "aggregate_schema_version": "1.0",
        "dataset_version": rows[0]["dataset_version"],
        "records": len(rows),
        "minimum_examples_per_decision_class": MIN_POSITIVE,
        "results": results,
        "decision_authority": "human protocol governance review required",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--cohort",
        action="append",
        default=[],
        help="repeat for each predeclared cohort code",
    )
    args = parser.parse_args()
    result = aggregate(load_rows(args.dataset), tuple(args.cohort))
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
