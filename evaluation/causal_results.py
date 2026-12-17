"""Score the three synthetic delivery logs without crediting a later retry for an earlier write."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from itertools import product
import json
from pathlib import Path
import sys

from evaluation import causal_dispatch_study as dispatch
from evaluation import causal_multiplex_study as streams
from evaluation import causal_provenance_study as endpoints
from evaluation.evidence import require

SLOTS = set(range(1, 25))
FIELDS = "eligible writes wrong_writes closed correct_closed false_closed open_eligible unwritten repeats withdrawn_source".split()
STUDIES = {
    "endpoints": (
        endpoints.KEY,
        tuple(
            product(
                endpoints.WORLDS,
                endpoints.ORDERS,
                endpoints.MAPS,
                endpoints.MAPS,
                endpoints.POLICIES,
            )
        ),
        "deliver",
    ),
    "dispatch": ("mode channels grant policy".split(), dispatch.CASES, "dispatch"),
    "streams": (
        "mode sequence order policy".split(),
        tuple(
            product(streams.MODES, streams.SEQUENCES, streams.ORDERS, streams.POLICIES)
        ),
        "start",
    ),
}


def read(root, phase, columns, cases):
    grouped = {case: [] for case in cases}
    with (root / (phase + ".csv")).open(newline="") as f:
        rows = csv.DictReader(f)
        require(rows.fieldnames and len(set(rows.fieldnames)) == len(rows.fieldnames))
        for row in rows:
            require(None not in row and None not in row.values())
            key = tuple(row[label] for label in columns)
            require(key in grouped)
            grouped[key].append(row)
    return grouped


def frame_sources(path, sequence, rows):
    """The sender's emission order is separate from service order and proposal labels."""
    offsets = {"none": [], "left": [0], "right": [1], "lr": [0, 1], "rl": [1, 0]}[
        sequence
    ]
    expected = {
        (left, pos): left + i
        for left in streams.LEFTS
        for pos, i in enumerate(offsets, 1)
    }
    sent, replies = {}, {}
    with path.open() as f:
        for line in f:
            left, kind, n, *info = json.loads(line)
            if kind == "sent":
                source, target = info
                require((left, n) in expected and (left, n) not in sent)
                require(expected[left, n] == source and target in (left, left + 1))
                sent[left, n] = (source, target)
            else:
                attempt, _, _, accepted = info
                require(
                    kind == "reply"
                    and attempt not in replies
                    and type(accepted) is bool
                )
                replies[attempt] = (left, n, int(accepted))
    require(sent.keys() == expected.keys())
    service = Counter()
    for r in rows:
        left, position = int(r["left"]), int(r["arrival"])
        require((left, position) in sent)
        src, target = sent.pop((left, position))
        service[left] += 1
        require(
            target == int(r["target"])
            and replies.pop(r["attempt"], None)
            == (left, service[left], int(r["accepted"]))
        )
        yield src
    require(not sent and not replies)


def deliveries(study, root, case, phase, rows, seen):
    if study == "streams":
        path = root / "_".join(case) / (phase + ".jsonl")
        sources = list(frame_sources(path, case[1], rows))
    else:
        sources = [int(r["source"]) for r in rows]
        require(set(sources) == SLOTS and {int(r["target"]) for r in rows} == SLOTS)
    require(len(sources) == len(set(sources)))
    for source, row in zip(sources, rows, strict=True):
        target, attempt, result = int(row["target"]), row["attempt"], row["result"]
        require(target in SLOTS and attempt not in seen)
        require(len(attempt) == 32 and bytes.fromhex(attempt).hex() == attempt)
        seen.add(attempt)
        require(result in ("applied", "held", "recorded", "retry", "unbound"))
        if study == "endpoints":
            require(source == int(row["ingress"]) == int(row["return_path"]))
            require(target == (source if case[0] == "healthy" else source % 24 + 1))
        yield source, target, attempt, result


def score(rows, winners, eligible, withdrawn):
    require(len(rows) == len(SLOTS) and {int(r["target"]) for r in rows} == SLOTS)
    totals = Counter(eligible=len(eligible))
    for row in rows:
        target = int(row["target"])
        uses = winners.get(target, [])
        result = row.get("decision", row.get("result"))
        require(result in ("held", "fulfilled"))
        supported = True
        if "decision" in row:
            require(row["attempt"] == (uses[0][1] if uses else ""))
            require(row["committed"] == str(int(bool(uses))))
            supported = row["sender"] == row["receiver"] == "1"
        closed = result == "fulfilled"
        correct = (
            closed
            and supported
            and target in eligible
            and len(uses) == 1
            and uses[0][0] == target
        )
        totals.update(
            writes=len(uses),
            wrong_writes=sum(source != target for source, _ in uses),
            closed=int(closed),
            correct_closed=int(correct),
            false_closed=int(closed and not correct),
            open_eligible=int(target in eligible and not closed),
            unwritten=int(target in eligible and not uses),
            repeats=max(0, len(uses) - 1),
            withdrawn_source=sum(source in withdrawn for source, _ in uses),
        )
    return totals


def reduce_logs(study, root):
    columns, cases, first = STUDIES[study]
    seen = set()
    history = {case: defaultdict(list) for case in cases}
    for phase, checkpoint in ((first, "review"), ("retry", "final")):
        arrivals = read(root, phase, columns, cases)
        decisions = read(root, checkpoint, columns, cases)
        totals = defaultdict(Counter)
        for case in cases:
            winners = history[case]
            withdrawn = (
                {i for i in SLOTS if i % 2 == 0}
                if study == "dispatch" and case[2] == "withdraw"
                else set()
            )
            eligible = set()
            for src, target, nonce, status in deliveries(
                study, root, case, phase, arrivals[case], seen
            ):
                if study != "endpoints" or src == target:
                    eligible.add(src)
                if status == "applied":
                    winners[target].append((src, nonce))
                elif status in ("recorded", "retry"):
                    require(target in winners)
            totals[case[-1]].update(
                score(decisions[case], winners, eligible - withdrawn, withdrawn)
            )
        for policy, counts in totals.items():
            yield [study, checkpoint, policy, *[counts[f] for f in FIELDS]]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in STUDIES:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    results = [r for name in STUDIES for r in reduce_logs(name, getattr(args, name))]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["study", "phase", "policy", *FIELDS])
    writer.writerows(results)
