"""Compare saved METTLE Quick evidence locally. Only aggregate data reaches stdout."""

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

# Mirror mettle.diagnostics for standalone plugin installs without the MCP runtime.
CHECKS = {
    "speed_math": ("correct_answer",),
    "chained_reasoning": ("correct_answer",),
    "token_prediction": ("correct_answer",),
    "instruction_following": ("instruction_followed", "factual_correct"),
    "consistency": ("semantically_consistent", "factual_correct", "natural_variation"),
}


class InvalidResult(ValueError):
    """Messages must never include file names or values from a result."""


@dataclass(frozen=True)
class Round:
    kind: str
    limit: int
    passed: bool
    correct: bool | None
    margin: int | None
    unanswered: bool | None

    @property
    def late(self) -> bool:
        return self.margin is not None and self.margin < 0


def read_round(row: dict, local: bool) -> Round:
    kind = row["type" if local else "challenge_type"]
    limit = row["time_limit_ms"]
    elapsed = row["response_time_ms"]
    passed = row["passed"]
    if kind not in CHECKS or type(passed) is not bool:
        raise InvalidResult("Expected a known Quick challenge and a Boolean verdict.")
    if type(limit) is not int or not 0 < limit <= 2**31 - 1:
        raise InvalidResult("Invalid challenge time limit.")
    if elapsed is not None and (
        type(elapsed) is not int or not 0 <= elapsed <= 2**31 - 1
    ):
        raise InvalidResult("Invalid elapsed time.")

    margin = None if elapsed is None else limit - elapsed
    unanswered = None
    if local:
        if margin is None:
            if row["timing"] not in ("unknown", "invalid"):
                raise InvalidResult("Missing elapsed time for a measured answer.")
        elif row["timing"] != ("late" if margin < 0 else "on_time"):
            raise InvalidResult("Diagnostic timing and time limit disagree.")
        recorded = row.get("headroom_ms", margin)
        if recorded != margin or type(recorded) is not type(margin):
            raise InvalidResult("Inconsistent time remaining.")
        correct = row["content_correct"]
        if correct is not None and type(correct) is not bool:
            raise InvalidResult("Invalid content verdict.")
        submission = row.get("submission")
        if submission not in (None, "answered", "blank", "skipped", "eof"):
            raise InvalidResult("Unknown submission status.")
        if submission is not None:
            unanswered = submission != "answered"
        if unanswered:
            correct = None
    else:
        details = row.get("details", {})
        if margin is None or not isinstance(details, dict):
            raise InvalidResult("Invalid Quick result fields.")
        checks = [details.get(key) for key in CHECKS[kind]]
        correct = all(checks) if all(type(v) is bool for v in checks) else None
        # Expired tasks have no check. An invalid clock can be recorded as zero.
        if details.get("time_ok") is not (margin >= 0):
            margin = None
        if passed and details.get("time_ok") is False:
            raise InvalidResult("Pass contradicts the recorded deadline check.")
    if passed and (
        unanswered or correct is False or (elapsed is not None and elapsed > limit)
    ):
        raise InvalidResult("Pass contradicts the recorded checks.")
    if not passed and correct is True and margin is not None and margin >= 0:
        raise InvalidResult("Failure contradicts the recorded checks.")
    return Round(kind, limit, passed, correct, margin, unanswered)


@dataclass
class Sample:
    sessions: int = 0
    rounds: list[Round] = field(default_factory=list)
    groups: dict[tuple[str, int], list[Round]] = field(
        default_factory=lambda: defaultdict(list)
    )
    profiles: set[tuple] = field(default_factory=set)
    sources: set[str] = field(default_factory=set)
    policies: set[str] = field(default_factory=set)
    challenge_ids: set[str] = field(default_factory=set)

    def add(self, record: dict) -> None:
        if "structuredContent" in record:
            if record.get("isError", False) is not False:
                raise InvalidResult("Expected a successful MCP result.")
            record = record["structuredContent"]
        if "operation" in record or "schema_version" in record:
            if (
                record.get("operation") != "mettle_get_result"
                or record.get("outcome") != "succeeded"
                or record.get("schema_version") != "mettle-control-v1"
            ):
                raise InvalidResult("Expected a successful mettle_get_result response.")
            record = record["data"]
        local = record.get("kind") == "quick_diagnostics_v1"
        rows = record.get("rounds" if local else "results")
        if not isinstance(rows, list) or not rows:
            raise InvalidResult(
                "Expected nonempty Quick diagnostics or a complete Quick result."
            )
        rounds = [read_round(row, local) for row in rows]
        if not local:
            # Repeat MCP reads of a completed session return the same challenge IDs.
            for row in rows:
                identifier = row["challenge_id"]
                if (
                    not isinstance(identifier, str)
                    or not identifier
                    or identifier in self.challenge_ids
                ):
                    raise InvalidResult(
                        "Missing or repeated challenge ID. Include each server run once."
                    )
                self.challenge_ids.add(identifier)
            passed = sum(r.passed for r in rounds)
            if (
                type(record["total"]) is not int
                or record["total"] != len(rounds)
                or type(record["passed"]) is not int
                or record["passed"] != passed
                or type(record["pass_rate"]) not in (float, int)
                or not math.isclose(record["pass_rate"], passed / len(rounds))
            ):
                raise InvalidResult(
                    "Quick totals disagree with the challenge verdicts."
                )
            policy = (record.get("badge_info") or {}).get("suite_policy_version")
            if policy:
                self.policies.add(policy)
        self.sources.add("CLI" if local else "server")
        self.sessions += 1
        self.profiles.add(tuple(sorted((r.kind, r.limit) for r in rounds)))
        self.rounds.extend(rounds)
        for r in rounds:
            self.groups[r.kind, r.limit].append(r)


def read_sample(path: Path) -> Sample:
    try:
        if not path.is_file() or path.stat().st_size > 8 * 1024 * 1024:
            raise InvalidResult("Expected a local JSON file up to 8 MiB.")
        data = json.loads(path.read_text(encoding="utf-8"))
        sample = Sample()
        for record in data if isinstance(data, list) else [data]:
            sample.add(record)
        if not sample.sessions:
            raise InvalidResult("The sample has no sessions.")
        return sample
    except InvalidResult:
        raise
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OverflowError,
        RecursionError,
    ):
        raise InvalidResult(
            "Could not read complete Quick records from this JSON file."
        ) from None


def rate(rows: list[Round]) -> float:
    return sum(r.passed for r in rows) / len(rows)


def counts(rows: list[Round]) -> str:
    return f"{sum(r.passed for r in rows)}/{len(rows)}"


def margin_text(rows: list[Round]) -> str:
    measured = [r.margin for r in rows if r.margin is not None]
    return f"{median(measured):+g}" if measured else "n/a"


def deadline_changes(before: Sample, after: Sample) -> list[str]:
    def single_correct_time(rows: list[Round]) -> int | None:
        if len(rows) != 1:
            return None
        row = rows[0]
        return (
            row.limit - row.margin if row.correct and row.margin is not None else None
        )

    notes = []
    for kind in sorted(CHECKS):
        old = [limit for name, limit in before.groups if name == kind]
        new = [limit for name, limit in after.groups if name == kind]
        # A mix of limits within a sample has no single before/after pair.
        if len(old) != 1 or len(new) != 1 or old == new:
            continue
        name = kind.replace("_", " ").capitalize()
        note = f"{name} limit changed from {old[0]:,} ms to {new[0]:,} ms."
        left, right = before.groups[kind, old[0]], after.groups[kind, new[0]]
        elapsed = single_correct_time(left)
        if elapsed is not None and elapsed == single_correct_time(right):
            note += f" Both correct responses took {elapsed:,} ms."
            if left[0].passed != right[0].passed:
                which = "first" if left[0].passed else "second"
                note += f" Only the {which} met its deadline."
        notes.append(note)
    return notes


def findings(samples: list[Sample]) -> list[str]:
    differences = []
    profiles = set.union(*(s.profiles for s in samples))
    mixes = {tuple(kind for kind, _ in profile) for profile in profiles}
    if len(mixes) > 1:
        differences.append("different challenge mixes")
    elif len(profiles) > 1:
        differences.append("different time limits")
    if len(set.union(*(s.sources for s in samples))) > 1:
        differences.append("mixed local and server clocks")
    if len(set.union(*(s.policies for s in samples))) > 1:
        differences.append("different recorded policies")
    if len(samples) == 2 and samples[0].challenge_ids & samples[1].challenge_ids:
        differences.append("overlapping server challenges")
    if differences:
        notes = ["**Do not rank these runs.** Found " + ", ".join(differences) + "."]
        if len(samples) == 2 and len(profiles) > 1:
            notes.extend(deadline_changes(*samples))
        return notes
    if len(samples) == 1:
        return []

    before, after = samples
    delta = 100 * (rate(after.rounds) - rate(before.rounds))
    summary = (
        f"Challenge pass rate changed by **{delta:+.1f} percentage points**."
        if delta
        else f"Overall challenge pass rate held at **{rate(after.rounds):.1%}**."
    )
    changes = []
    for key in sorted(before.groups):
        old, new = rate(before.groups[key]), rate(after.groups[key])
        if old != new:
            name = key[0].replace("_", " ").capitalize()
            changes.append(
                f"{name} {'fell' if new < old else 'rose'} from {old:.1%} to {new:.1%}."
            )
    return [summary, *changes]


def report(samples: list[Sample]) -> str:
    comparison = len(samples) == 2
    names = ["Baseline", "Candidate"] if comparison else ["Sample"]
    lines = ["## METTLE Quick " + ("comparison" if comparison else "evaluation")]
    if summary := findings(samples):
        lines.extend(["", *summary])

    def table_row(*cells: object) -> None:
        lines.append("| " + " | ".join(map(str, cells)) + " |")

    lines.append("")
    table_row("Measure", *names)
    table_row("---", *(["---:"] * len(samples)))
    table_row("Sessions", *(s.sessions for s in samples))
    table_row(
        "Challenges passed",
        *(f"{counts(s.rounds)} ({rate(s.rounds):.1%})" for s in samples),
    )
    for label, test in (
        ("Late", lambda r: r.late),
        ("Correct but late", lambda r: r.late and r.correct is True),
        ("Content check failed", lambda r: r.correct is False),
        ("Both late and incorrect", lambda r: r.late and r.correct is False),
        ("Content unknown", lambda r: r.correct is None),
        ("Timing unknown or invalid", lambda r: r.margin is None),
    ):
        table_row(label, *(sum(test(r) for r in s.rounds) for s in samples))
    if any(r.unanswered is not None for s in samples for r in s.rounds):
        table_row(
            "No answer recorded by CLI",
            *(
                sum(r.unanswered is True for r in s.rounds)
                if all(r.unanswered is not None for r in s.rounds)
                else "n/a"
                for s in samples
            ),
        )
    lines.append("")
    if comparison:
        lines.extend(
            [
                "Each pair shows baseline → candidate. A dash means there was no result "
                "for that challenge at that time limit.",
                "",
            ]
        )
    table_row(
        "Challenge",
        "Limit (ms)",
        "Passed",
        "Late",
        "Content failed",
        "Median margin (ms)",
    )
    table_row("---", "---:", "---:", "---:", "---:", "---:")
    for key in sorted(set().union(*(s.groups for s in samples))):
        groups = [s.groups.get(key) for s in samples]
        cells = [
            " → ".join(str(metric(g)) if g else "-" for g in groups)
            for metric in (
                counts,
                lambda g: sum(r.late for r in g),
                lambda g: sum(r.correct is False for r in g),
                margin_text,
            )
        ]
        table_row(*key, *cells)
    lines.extend(
        [
            "",
            "A challenge can fail both checks. Margin is the time left at submission. "
            "Zero meets the deadline. A negative margin means the answer was late. "
            "Medians exclude unknown or invalid times.",
            "",
            "These observations describe the supplied challenges only. Repeat under the same "
            "policy and transport before attributing a change to a model or configuration.",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    args = parser.parse_args()
    samples = []
    for name in ("baseline", "candidate"):
        path = getattr(args, name)
        if path is not None:
            try:
                samples.append(read_sample(path))
            except InvalidResult as exc:
                parser.error(f"{name} input: {exc}")
    print(report(samples))


if __name__ == "__main__":
    main()
