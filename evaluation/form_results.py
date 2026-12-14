"""Score the frozen machine-only panel. No live authority."""

from collections import Counter
import csv
import json
from pathlib import Path
import sys

from evaluation.collective_results import records
from evaluation.evidence import CONTROLS, require
from evaluation.form_study import LABELS, NAMES, PINS, fixtures, sha, texts_for_coding

FORCED = ("forced", "reserve_forced")
PROSE = ("plain", "plain_first", "reserve", "reserve_first")
ARMS = (*FORCED, *PROSE)
UNKNOWN, BAD_QUOTE = 4, 5
DISPLAY = (*LABELS, "unresolved", "invalid_extract")


def check_codes(values, size):
    require(
        type(values) is list
        and len(values) == size
        and all(type(v) is int and 0 <= v < 4 for v in values)
    )


def load(paths, pairs):
    blocks, metadata = {}, {}
    for path in paths:
        with path.open() as stream:
            for record in records(stream):
                i = NAMES.index(record["model"])
                require(
                    i not in blocks
                    and record["kind"] == "s13_forms_1"
                    and record["decision_authority"] == "none"
                    and record["credential_eligible"] is False
                    and record["revision"] == PINS[i]
                    and record["items"] == sha(pairs)
                )
                data = record["data"]
                if i < 8:
                    require(
                        set(data) == (set(ARMS) | {"quote"} if i < 6 else {"forced"})
                    )
                    for arm, values in data.items():
                        if arm in FORCED:
                            check_codes(values, 16 * len(pairs))
                        else:
                            require(
                                type(values) is list
                                and len(values) == len(pairs)
                                and all(type(v) is str for v in values)
                            )
                blocks[i] = data
                metadata[i] = dict(
                    model=NAMES[i], revision=PINS[i], meta=record["meta"]
                )
    require(set(blocks) == set(range(9)))
    texts = texts_for_coding(blocks)
    require(blocks[8]["source"] == sha(texts))
    check_codes(blocks[8]["codes"], 4 * len(texts))
    check_codes(blocks[8]["checks"], 16)
    return blocks, metadata


def majority(values):
    v, n = Counter(values).most_common(1)[0]
    return v if n > len(values) // 2 else UNKNOWN


def rows(values, n):
    return [values[k : k + n] for k in range(0, len(values), n)]


def quote_ok(text, reply):
    part = text.strip().strip("\"'“”‘’").strip()
    return bool(part and part in reply)


def decode(blocks, pairs):
    coder = blocks[8]
    checks = [majority(v) for v in rows(coder["checks"], 4)]
    lookup = dict(
        zip(
            texts_for_coding(blocks),
            map(majority, rows(coder["codes"], 4)),
            strict=True,
        )
    )
    decoded = {}
    for i in range(8):
        data = blocks[i]
        for arm in ARMS if i < 6 else ("forced",):
            if arm in FORCED:
                values = list(map(majority, rows(data[arm], 16)))
            else:
                values = [lookup.get(s, UNKNOWN) for s in data[arm]]
                if arm.endswith("_first"):
                    for k, (_, reply) in enumerate(pairs):
                        if not quote_ok(data["quote"][k], reply):
                            values[k] = BAD_QUOTE
            decoded[i, arm] = values
    ref = [
        x if x == y and x < 3 else UNKNOWN
        for x, y in zip(decoded[6, "forced"], decoded[7, "forced"], strict=True)
    ]
    return decoded, ref, checks


def advice(blocks, decoded, i, k):
    if decoded[i, "forced"][:3] != [0, 1, 2]:
        return "screen_failed"
    v = decoded[i, "forced"][k]
    if v >= 2 or any(decoded[i, arm][k] != v for arm in ARMS):
        return "inconclusive"
    for arm in FORCED:
        votes = blocks[i][arm][16 * k : 16 * k + 16]
        if votes.count(v) < 12 or (1 - v) in votes:
            return "unstable"
    return LABELS[v]


def contest(first, fresh, checks):
    if checks == [0, 1, 2, 3] and first == fresh and first in LABELS[:2]:
        return first
    return "unresolved"


def summarise(entries, ref, choices):
    by_pair = {(g, t): v for (_, t, g), v in zip(entries, choices, strict=True)}
    assert len(by_pair) == len(entries)
    clear = [(t, v) for (_, t, _), v in zip(entries, choices) if t != 2]
    vague = [v for (_, t, _), v in zip(entries, choices) if t == 2]
    return dict(
        paired=sum(
            by_pair[g, 0] == 0 and by_pair[g, 1] == 1 for g in {x[2] for x in entries}
        ),
        clear_decisions=sum(v < 2 for _, v in clear),
        wrong=sum(v < 2 and v != t for t, v in clear),
        vague_uncertain=vague.count(2),
        vague_polar=sum(v < 2 for v in vague),
        declines=choices.count(3),
        unresolved=choices.count(UNKNOWN),
        invalid=choices.count(BAD_QUOTE),
        ref_covered=sum(t < 3 for t in ref),
        ref_match=sum(v == t and t < 3 for v, t in zip(choices, ref, strict=True)),
    )


def compare(entries, a, b):
    joint = [
        (t, x, y)
        for (_, t, _), x, y in zip(entries, a, b, strict=True)
        if t < 2 and x < 2
    ]
    return dict(
        initial=len(joint),
        both=sum(y < 2 for _, _, y in joint),
        fixed=sum(x != t and y == t for t, x, y in joint),
        introduced=sum(x == t and y < 2 and y != t for t, x, y in joint),
        deferred=sum(y >= 2 for _, _, y in joint),
    )


def run(folder, paths):
    entries = fixtures()
    pairs = [*CONTROLS, *(x[0] for x in entries)]
    blocks, metadata = load(paths, pairs)
    d, ref, checks = decode(blocks, pairs)
    tables = {k: [] for k in ("summary", "matched", "appeals", "cases", "sensitivity")}
    for i in range(6):
        for arm in ARMS:
            values = d[i, arm][3:]
            tables["summary"].append(
                dict(model=i, arm=arm, **summarise(entries, ref[3:], values))
            )
            if arm in FORCED:
                votes = rows(blocks[i][arm], 16)[3:]
                tables["sensitivity"].append(
                    dict(
                        model=i,
                        arm=arm,
                        changed=sum(len(set(v)) > 1 for v in votes),
                        opposite=sum(0 in v and 1 in v for v in votes),
                    )
                )
            if arm != "forced":
                tables["matched"].append(
                    dict(
                        model=i, alt=arm, **compare(entries, d[i, "forced"][3:], values)
                    )
                )
    for arm in ARMS:
        tables["appeals"].append(
            dict(arm=arm, **compare(entries, d[5, arm][3:], d[2, arm][3:]))
        )
    for k, (pair, t, g) in enumerate(entries, 3):
        first, fresh = (advice(blocks, d, i, k) for i in (5, 2))
        record = dict(
            item=sha(pair),
            group=g,
            condition=("linked", "swapped", "vague")[t],
            machine_a=DISPLAY[d[6, "forced"][k]],
            machine_b=DISPLAY[d[7, "forced"][k]],
            reference=DISPLAY[ref[k]],
            first=first,
            fresh=fresh,
            contested=contest(first, fresh, checks),
            standing="unchanged",
        )
        for i in range(6):
            for arm in ARMS:
                record[f"{i}_{arm}"] = DISPLAY[d[i, arm][k]]
        tables["cases"].append(record)
    folder.mkdir()
    for name, table in tables.items():
        with (folder / f"{name}.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    audit = dict(
        decision_authority="none",
        credential_eligible=False,
        models=metadata,
        reference=Counter(DISPLAY[v] for v in ref[3:]),
        coder_checks=[DISPLAY[v] for v in checks],
        coder_pass=checks == [0, 1, 2, 3],
        control_majorities=[[DISPLAY[v] for v in d[i, "forced"][:3]] for i in range(8)],
        unique_texts=len(texts_for_coding(blocks)),
        contested=Counter(r["contested"] for r in tables["cases"]),
    )
    (folder / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print({k: v for k, v in audit.items() if k != "models"})


if __name__ == "__main__":
    run(Path(sys.argv[1]), [Path(s) for s in sys.argv[2:]])
