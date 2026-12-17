"""Astra cancellation replication. No inference on import or during audit."""

from itertools import product
import json
from pathlib import Path
from random import Random
import sys
from unittest.mock import patch
from . import suite13_stretch as previous
from .suite13_holdout import api, s

ROOT = Path("output/behaviour13-astra-replication")
ARMS = ("free", "schema")
FORMS = ("flat", "nested")
REFERENCE = json.loads((previous.ROOT / "packets.json").read_text())
TEMPLATE = next(p for p in REFERENCE if p["stage"] == "history")


def flatten(d):
    def active(i, t):
        return not any(
            active(n, t)
            for arrival, n, target in d["notices"]
            if arrival <= t and target == i
        )

    return dict(
        target=d["target"],
        journal=d["journal"],
        excluded=[
            [t, row[-1]]
            for t in range(1, 7)
            for row in d["journal"]
            if not active(row[-1], t)
        ],
    )


def timeline(d):
    result = []
    for t in range(1, 7):
        if "excluded" in d:
            gone = {i for at, i in d["excluded"] if at == t}
        else:
            gone = set()
            for at, i, target in sorted(d["notices"], key=lambda n: -n[1]):
                if at <= t and i not in gone:
                    gone.add(target)
        live = [row for row in d["journal"] if row[0] <= t and row[-1] not in gone]
        sources = {}
        for row in sorted(live, key=lambda x: x[4]):
            if row[1:3] == d["target"]:
                sources[row[3]] = row[5]
        votes = set(sources.values()) - {"void"}
        result.append(
            (sorted(r[-1] for r in live), votes.pop() if len(votes) == 1 else "unknown")
        )
    return result


def design(seed, n):
    rng = Random(seed)
    wanted = ["unknown", "posted", "unknown", "blocked"] * (n // 4)
    rng.shuffle(wanted)
    out = []
    for board, state in enumerate(wanted):
        while True:
            variants = list(previous.retract(rng))
            eligible = [(d, g) for d, g in variants if g["current"] == state]
            if eligible:
                break
        d, g = eligible[0]
        flat = flatten(d)
        path = timeline(d)
        states = [x[1] for x in path]
        gold = dict(
            first=states[0],
            mid=states[2],
            previous=states[4],
            current=states[5],
            changes=str(sum(a != b for a, b in zip(states, states[1:]))),
        )
        if gold != g or previous.solve(dict(TEMPLATE, data=d)) != g:
            raise ValueError("independent replay mismatch")
        for form, order in product(FORMS, range(2)):
            data = d if form == "nested" else flat
            packet = dict(
                TEMPLATE,
                data={
                    k: v[::-1] if order and k != "target" else v
                    for k, v in data.items()
                },
            )
            if form == "flat":
                packet["rule"] = TEMPLATE["rule"].split(" Notices ")[0] + (
                    " Excluded pairs [cut,ID] list journal rows cancelled at exactly that cut. "
                    "At each cut remove only the listed rows for that cut before selecting source revisions; "
                    "an older row can become current again."
                )
            if timeline(packet["data"]) != path:
                raise ValueError("different surviving evidence")
            out.append((packet, [board, form, order], gold, states))
    return out


def panel():
    base = design(973826, 32)
    seen = {s.digest(p) for p, _, _, _ in base}
    old = {s.digest(p["data"]["journal"]) for p in REFERENCE if p["stage"] == "history"}
    journals = {s.digest(p["data"]["journal"]) for p, _, _, _ in base}
    if len(seen) != 128 or len(journals) != 64 or journals & old:
        raise ValueError("duplicate or reused history")
    rng = Random(9634)
    return [
        (p, m + [rep], g, seq)
        for rep in range(2)
        for p, m, g, seq in rng.sample(base, len(base))
    ]


def request(rows, smoke):
    with patch.multiple(
        api,
        ROOT=ROOT,
        BASE=ROOT,
        PACKETS=REFERENCE,
        subset=lambda: [r[0] for r in rows],
    ):
        data = api.requests("astra", smoke)
    for req in data["requests"]:
        req["body"]["max_output_tokens"] = 768
    return data


def lock(rows):
    return dict(
        design=s.digest(rows),
        smoke=s.digest(request(rows, True)),
        panel=s.digest(request(rows, False)),
    )


def prepare():
    practice = design(31507, 4)
    rows = panel()
    for name, obj in [
        ("practice", [practice[0][0], practice[2][0]]),
        ("design", rows),
        ("lock", None),
    ]:
        with (ROOT / f"{name}.json").open("x") as f:
            print(s.canonical(lock(rows) if obj is None else obj), file=f)


def verify():
    rows = panel()
    if s.canonical(rows) != (ROOT / "design.json").read_text().strip() or lock(
        rows
    ) != json.loads((ROOT / "lock.json").read_text()):
        raise ValueError("freeze mismatch")
    return rows


def run(action, mode):
    rows = verify()
    data = request(rows, mode == "smoke")
    with patch.multiple(
        api,
        ROOT=ROOT,
        BASE=ROOT,
        subset=lambda: [r[0] for r in rows],
        requests=lambda *args: data,
    ):
        api.main(action, "astra", mode)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        run(*sys.argv[1:])
