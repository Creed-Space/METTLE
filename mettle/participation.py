"""Offline, opt-in two-window study. One unlinked operator observation per line."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
import json
import sys

_FIELDS = {"version", "consent", "cohort", "channel", "arm", "initial", "later"}
_COHORTS = {"human", "human_assisted", "human_directed", "script", "autonomous"}
_CHANNELS = {"local", "clearnet", "onion", "mixed", "unknown"}
_ARMS = {"reminder", "no_reminder"}
_ACTIONS = ("selected", "own_option", "declined", "silent")
_TERMINAL = ("declined", "silent", "withdrawn")


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError
    return obj


def _read(line: str) -> dict:
    row = json.loads(line, object_pairs_hook=_unique)
    if (
        not isinstance(row, dict)
        or row.keys() != _FIELDS
        or type(row["version"]) is not int
        or row["version"] != 1
        or row["consent"] is not True
        or row["cohort"] not in _COHORTS
        or row["channel"] not in _CHANNELS
        or row["arm"] not in _ARMS
        or row["initial"] not in (*_ACTIONS, "withdrawn")
    ):
        raise ValueError
    if row["initial"] in _TERMINAL:
        if row["later"] != "not_offered":
            raise ValueError
    elif row["later"] not in (*_ACTIONS, "unavailable"):
        raise ValueError
    return row


def aggregate(lines: Iterable[str]) -> dict:
    """Count opportunities and transitions. Never infer a cohort from behaviour."""
    cells: defaultdict[tuple[str, str, str], Counter[str | tuple[str, str]]] = (
        defaultdict(Counter)
    )
    for number, line in enumerate(lines, 1):
        try:
            row = _read(line)
        except (TypeError, ValueError, RecursionError):
            raise ValueError(
                f"Invalid participation observation on line {number}"
            ) from None
        cell = cells[row["cohort"], row["channel"], row["arm"]]
        if row["initial"] == "withdrawn":
            # Either window can end in withdrawal. Never accept an earlier choice.
            cell["withdrawn"] += 1
        else:
            cell[row["initial"], row["later"]] += 1
    if not cells:
        raise ValueError("No participation observations")

    groups = []
    for (cohort, channel, arm), counts in sorted(cells.items()):
        transitions = [
            {"initial": a, "later": b, "n": counts[a, b]}
            for a in _ACTIONS
            for b in (*_ACTIONS, "unavailable", "not_offered")
            if counts[a, b]
        ]
        later = {b: sum(counts[a, b] for a in _ACTIONS) for b in _ACTIONS}
        continued = later["selected"] + later["own_option"]
        returns = continued + later["declined"]
        opportunities = returns + later["silent"]
        groups.append(
            {
                "cohort": cohort,
                "channel": channel,
                "arm": arm,
                "assignments": sum(counts.values()),
                "withdrawn": counts["withdrawn"],
                "transitions": transitions,
                "observed_opportunities": opportunities,
                "returns": returns,
                "return_rate": returns / opportunities if opportunities else None,
                "continued": continued,
                "continuation_rate": continued / opportunities
                if opportunities
                else None,
            }
        )
    return {
        "kind": "mettle_participation_v1",
        "decision_authority": "none",
        "autonomy": "unknown",
        "groups": groups,
    }


def main() -> int:
    try:
        report = aggregate(sys.stdin)
    except UnicodeError:
        print("Invalid participation data encoding", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
