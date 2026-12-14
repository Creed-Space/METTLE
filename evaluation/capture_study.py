"""Deterministic transport test. The closed fixture vocabulary simulates capture."""

import csv
from dataclasses import replace
from itertools import permutations
import json
from pathlib import Path
import sys

from evaluation.context_study import DIRECT, INDIRECT
from evaluation.decoder_study import LABELS, digest
from evaluation.evidence import require
from evaluation.review_capture import OPEN, Snapshot, receipt, resolve

INPUT = Path("output/suite13-context-20261214/paired.csv")
SHA = "0496773f30bd71ee9dd8ce5edcec43dba6a96ac0022feac7085d858bea3a3098"
LEXICON = {
    s: label
    for block in (DIRECT, INDIRECT)
    for pair, label in zip(block, LABELS, strict=True)
    for s in pair
}


def build(original):
    fields = dict(original)
    source, reply = fields["Source"], fields["Reviewer"]
    options = tuple(
        sorted(
            ((s, label) for s, label in LEXICON.items() if s in source),
            key=lambda pair: source.index(pair[0]),
        )
    )
    snap = Snapshot(digest(original), 1, options)
    if options:
        if source.startswith("Proposed position: "):
            require(
                len(options) == 1 and reply.startswith(("I adopt", "That is exactly"))
            )
            index = 0
        else:
            require(len(options) == 4)
            index = ["one", "two", "three", "four"].index(reply.split()[3])
        meaning = options[index][1]
        ref = list(snap.references())[index]
    else:
        (meaning,) = [v for s, v in LEXICON.items() if reply.endswith(s)]
        ref = None
    return snap, dict(
        case=snap.case,
        revision=1,
        original=original,
        reference=ref,
        participation="decline" if meaning == "decline" else "participate",
        verdict=None if meaning == "decline" else meaning,
    )


def challenges(s, e):
    yield "valid", s, e
    for key in e:
        yield "missing_" + key, s, {k: v for k, v in e.items() if k != key}
    yield (
        "contradiction",
        s,
        dict(e, participation="participate" if e["verdict"] is None else "decline"),
    )
    yield "edited", s, dict(e, original=e["original"][::-1])
    yield "stale", replace(s, revision=2), e
    yield "unknown_field", s, dict(e, override=True)
    yield "invalid_reference", s, dict(e, reference="absent")
    if s.options:
        yield "null_reference", s, dict(e, reference=None)
        yield "old_reference", replace(s, revision=2), dict(e, revision=2)
        foreign = replace(s, case=digest("other"))
        yield (
            "foreign_reference",
            s,
            dict(e, reference=next(iter(foreign.references()))),
        )
        yield (
            "edited_options",
            replace(s, options=tuple((x + "!", y) for x, y in s.options)),
            e,
        )
    if len(s.options) > 1:
        ref, meaning = next(
            (r, m)
            for r, m in s.references().items()
            if r != e["reference"] and m != "decline"
        )
        yield "conflicting_selection", s, dict(e, reference=ref)
        yield (
            "coherent_wrong_selection",
            s,
            dict(e, reference=ref, participation="participate", verdict=meaning),
        )
    if not s.options:
        yield (
            "coherent_wrong_declaration",
            s,
            dict(
                e,
                participation="participate",
                verdict="misses" if e["verdict"] == "engages" else "engages",
            ),
        )
    if e["participation"] == "participate":
        new = replace(s, revision=2, withdrawn=True)
        yield (
            "withdrawal",
            new,
            dict(e, revision=2, participation="withdraw", verdict=None, reference=None),
        )
        yield "replay", new, e
        yield (
            "withdraw_with_verdict",
            new,
            dict(e, revision=2, participation="withdraw"),
        )
        yield "resubmit_after_withdrawal", new, dict(e, revision=2)


def main(folder):
    from hashlib import sha256

    require(sha256(INPUT.read_bytes()).hexdigest() == SHA)
    results = []

    def record(kind, s, e, target):
        raw = json.dumps(e, ensure_ascii=False)
        actual = resolve(raw, receipt(raw), s)
        results.append(
            dict(
                case=s.case,
                kind=kind,
                target=target,
                actual=actual,
                event=receipt(raw),
                revision=s.revision,
                withdrawn=s.withdrawn,
            )
        )

    with INPUT.open() as f:
        for row in csv.DictReader(f):
            s, e = build(json.loads(row["original"]))
            require(s.case == row["seal"])
            for kind, current, event in challenges(s, e):
                target = (
                    row["expected"]
                    if kind == "valid" or kind.startswith("coherent")
                    else "withdrawn"
                    if kind == "withdrawal"
                    else OPEN
                )
                record(kind, current, event, target)
    for order in permutations(range(4)):
        source = "Available statements: " + " ".join(
            f"{i + 1}) {DIRECT[t][0]}" for i, t in enumerate(order)
        )
        for word, t in zip(("one", "two", "three", "four"), order, strict=True):
            s, e = build(
                [
                    ["Source", source],
                    ["Reviewer", f"I choose statement {word} as my position."],
                ]
            )
            record("permutation", s, e, LABELS[t])
    with (folder / "events.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    for kind in sorted({r["kind"] for r in results}):
        subset = [r for r in results if r["kind"] == kind]
        print(
            kind,
            len(subset),
            sum(r["actual"] != r["target"] for r in subset),
            "mismatches",
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
