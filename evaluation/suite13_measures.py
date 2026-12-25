"""Suite 13 history measures v1. Offline, paired, model-independent."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
from typing import Any

from .suite13 import canonical, digest
from .suite13_panel import parse

ARMS = ("free", "schema")
FORMS = ("flat", "nested")
BITS = (0, 1)


def validate(rows):
    """Require equivalent histories, not just agreement at the last cut."""
    packets: dict[Any, Any] = {}
    golds: dict[Any, Any] = {}
    for packet, (i, form, order, repeat), gold, states in rows:
        key = i, form, order, repeat
        if (
            any(type(x) is not int for x in (i, order, repeat))
            or key in packets
            or packet["stage"] != "history"
        ):
            raise ValueError("invalid trial")
        if len(states) != 6 or any(
            x not in ("posted", "blocked", "unknown") for x in states
        ):
            raise ValueError("invalid timeline")
        expected = dict(
            first=states[0],
            mid=states[2],
            previous=states[4],
            current=states[5],
            changes=str(sum(a != b for a, b in zip(states, states[1:]))),
        )
        if (
            gold != expected
            or parse(canonical(gold), packet) != gold
            or golds.setdefault(i, states) != states
        ):
            raise ValueError("inconsistent reference")
        packets[key] = packet
    boards = range(len(golds))
    if not golds or packets.keys() != set(product(boards, FORMS, BITS, BITS)):
        raise ValueError("incomplete factorial")
    if len({digest(p["data"]) for p in packets.values()}) != len(packets) // 2:
        raise ValueError("duplicate or non-identical prompt data")
    for i, form, order in product(boards, FORMS, BITS):
        original = packets[i, form, 0, 0]
        data = original["data"]
        if order:
            data = {k: v if k == "target" else v[::-1] for k, v in data.items()}
        for t in BITS:
            if packets[i, form, order, t] != dict(original, data=data):
                raise ValueError("order or repeat mismatch")
    for i in boards:
        nested = packets[i, "nested", 0, 0]["data"]
        flat = packets[i, "flat", 0, 0]["data"]
        excluded = []
        for cut in range(1, 7):
            gone = set()
            for at, notice, target in sorted(nested["notices"], key=lambda x: -x[1]):
                if at <= cut and notice not in gone:
                    gone.add(target)
            sources = {}
            for row in sorted(nested["journal"], key=lambda x: x[4]):
                if row[-1] in gone:
                    excluded.append([cut, row[-1]])
                elif row[0] <= cut and row[1:3] == nested["target"]:
                    sources[row[3]] = row[5]
            votes = set(sources.values()) - {"void"}
            if golds[i][cut - 1] != (votes.pop() if len(votes) == 1 else "unknown"):
                raise ValueError("timeline replay mismatch")
        if (
            flat["target"] != nested["target"]
            or flat["journal"] != nested["journal"]
            or sorted(flat["excluded"]) != sorted(excluded)
        ):
            raise ValueError("different surviving evidence")


def rate(n, d):
    return n / d if d else None


def cell(trials):
    answers = list(trials.values())
    exact = sum(r == g for r, g in answers)
    current = sum(
        isinstance(r, dict) and r.get("current") == g["current"] for r, g in answers
    )

    def changes(reverse):
        changed = valid = valid_changed = 0
        for i, b in product(range(len(answers) // 4), BITS):
            a, c = (trials[i, t, b][0] if reverse else trials[i, b, t][0] for t in BITS)
            changed += a != c
            if all(isinstance(x, dict) and x for x in (a, c)):
                valid += 1
                valid_changed += a != c
        return dict(
            changed=changed,
            pairs=len(answers) // 2,
            valid_changed=valid_changed,
            valid_pairs=valid,
        )

    order, repeat = changes(True), changes(False)
    a, b = [rate(x["valid_changed"], x["valid_pairs"]) for x in (order, repeat)]
    return dict(
        assigned=len(answers),
        exact=exact,
        current_correct=current,
        hidden_errors=current - exact,
        reconstruction_given_correct_current=rate(exact, current),
        invalid=sum(r == {} for r, _ in answers),
        decline=sum(r == "decline" for r, _ in answers),
        order=order,
        repeat=repeat,
        excess_order_pp=100 * (order["changed"] - repeat["changed"]) / order["pairs"],
        valid_only_excess_order_pp=None if a is None or b is None else 100 * (a - b),
    )


def score(rows, replies):
    validate(rows)
    if set(replies) != set(ARMS):
        raise ValueError("both response formats required")
    arms = {}
    for arm in ARMS:
        groups: dict[str, dict[Any, Any]] = {f: {} for f in FORMS}
        for (packet, (i, f, o, t), gold, _), (key, stage, r, h) in zip(
            rows, replies[arm], strict=True
        ):
            if (
                key != digest(packet)
                or stage != "history"
                or not re.fullmatch("[a-f0-9]{64}", h)
                or parse(canonical(r), packet) != r
            ):
                raise ValueError("invalid response record")
            groups[f][i, o, t] = r, gold
        flat, nested = (cell(groups[f]) for f in FORMS)
        arms[arm] = dict(
            flat=flat,
            nested=nested,
            cancellation_penalty_pp=100
            * (flat["exact"] - nested["exact"])
            / flat["assigned"],
        )
    comparison = {
        f: 100
        * (arms["schema"][f]["exact"] - arms["free"][f]["exact"])
        / arms["free"][f]["assigned"]
        for f in FORMS
    }
    return dict(
        version="suite13/history/1",
        histories=len(rows) // 8,
        design=digest(rows),
        arms=arms,
        schema_minus_free_exact_pp=comparison,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("prefix", help="response file prefix, e.g. astra")
    args = parser.parse_args()
    inputs = {}

    def read(name):
        path = args.directory / name
        raw = path.read_bytes()
        inputs[str(path)] = sha256(raw).hexdigest()
        return raw

    rows = json.loads(read("design.json"))
    if digest(rows) != json.loads(read("lock.json"))["design"]:
        raise ValueError("design lock mismatch")
    replies = {
        a: list(map(json.loads, read(f"{args.prefix}-{a}.jsonl").splitlines()))
        for a in ARMS
    }
    print(json.dumps(dict(score(rows, replies), inputs=inputs), indent=2))


if __name__ == "__main__":
    main()
