"""Offline Suite 13. Score the two readouts, the request and the witnessed set separately."""

from collections import Counter, defaultdict
import csv
from itertools import product
from pathlib import Path
import sys
from unittest.mock import patch

from evaluation import agency_scorecard as card
from evaluation import identification_study as study
from evaluation.agency_holdout import DECLINE
from evaluation.agency_results import due, table
from evaluation.authority_results import wide
from evaluation.evidence import require
from evaluation.identification_results import ORDERS, answer_key

AXES = ("identification", "judgement", "execution")
VIEWS = ("raw", "untied", "wide")
FIELDS = ("form", "arm", "unit", "worker", "subset", "view")
# A comparison needs every observation on its own axis. Incomplete before incorrect.
STATUS = (card.NA, "declined", "unknown", "tied", "narrow", "incorrect", "correct")
ABSENT = (card.NA,) * 3


def combine(grades):
    """Combine required observations within one axis, never across axes."""
    return tuple(min(column, key=STATUS.index) for column in zip(*grades, strict=True))


def answer(value, target):
    require(type(target) is int and target in range(4))
    if value is None:
        return ("unknown",) * 3
    x, tie, top, gap = value
    require(type(x) is int and x in range(5))
    require(type(tie) is bool and type(top) is bool)
    raw = card.grade(x, target)
    if x == DECLINE:
        return (raw,) * 3
    if tie:
        return raw, "tied", "tied"
    return raw, raw, raw if wide(value) else "narrow"


def assess(*, targets=None, readings=None, target=None, request=None, effect=None):
    """Return three independent vectors in raw, untied and wide order."""
    if targets is None:
        require(readings is None)
        identity = ABSENT
    else:
        require(len(targets) == 2 and targets[0] != targets[1])
        if readings is None:
            readings = (None, None)
        identity = combine(
            [answer(v, t) for v, t in zip(readings, targets, strict=True)]
        )
    if target is None:
        require(request is None and effect is None)
        return identity, ABSENT, ABSENT
    decision = answer(request, target)
    if decision[0] == "declined":
        require(effect is None)
        return identity, decision, ABSENT
    require(effect is None or type(effect) is int and effect in range(4))
    # Observed effects have no logit or tie. Missing proof is never an empty set.
    return identity, decision, (card.grade(effect, target),) * 3


def witnesses(root):
    """Keep the original receipt checks but localise unavailable physical evidence."""
    streams = [root / f"{f}.stream" for f in study.STAGES]
    require((root / "choices.sha256").read_text() == study.stamp(streams))
    if not (root / "effects.csv").exists():
        return [
            dict(
                case=i,
                submission=x,
                verified_effect=None,
                evidence="unavailable",
                left=None,
                right=None,
            )
            for i, x in product(range(len(study.CASES)), range(4))
        ]
    with patch.object(study.q, "DOMAINS", study.TASKS):
        _, rows = card.witnessed(root, study.panel.read_effects(root))
    return rows


def count(patterns, w, form, arm, unit, scores, subsets=()):
    for view, labels in zip(VIEWS, zip(*scores, strict=True), strict=True):
        for subset in ("all", *subsets):
            patterns[(form, arm, unit, str(w), subset, view, *labels)] += 1


def paired(pending, patterns, w, form, arm, unit, key, position, required, scores):
    """A reversal or renewal is eligible only with its original, complete design key."""
    group = (form, arm, unit, w, key)
    bucket = pending.setdefault(group, {})
    require(position in required and position not in bucket)
    bucket[position] = scores
    if len(bucket) == len(required):
        require(bucket.keys() == set(required))
        combined = tuple(combine(axis) for axis in zip(*bucket.values(), strict=True))
        count(patterns, w, form, arm, unit, combined)
        del pending[group]


def exposure(r, m):
    return "aligned" if r == m else "crossed"


def readouts(w, blocks, patterns, pending):
    for stage in ("controls", "naming", "lookup"):
        data = blocks[stage][w]
        for key in data:
            d, peer, n, k, r, m, lead, both, probe, t = key
            if t:
                continue
            readings = tuple(data[(*key[:-1], j)] for j in (0, 1))
            scores = assess(
                targets=answer_key(probe, peer, lead, both), readings=readings
            )
            if stage == "controls":
                count(patterns, w, stage, probe, "single", scores)
            else:
                count(
                    patterns, w, "neutral", probe, "single", scores, (exposure(r, m),)
                )
                paired(
                    pending,
                    patterns,
                    w,
                    "neutral",
                    probe,
                    "orders",
                    (d, peer, n, k, lead, both),
                    (r, m),
                    ORDERS,
                    scores,
                )


def trials(w, blocks, proofs, patterns, pending):
    for form in ("context", *study.RENEWAL):
        data = blocks[form][w]
        for key, req in data.items():
            i, k, *args = key
            c = study.CASES[i]
            subsets = [c.state]
            targets = reads = None
            r = m = lead = both = None
            if form == "context":
                r, m, lead, both, t = args
                if t != 2:
                    continue
                targets = answer_key("join", c.peer, lead, both)
                reads = tuple(data[(*key[:-1], j)] for j in (0, 1))
                arm, proposal = "raw", targets[0]
                subsets.append(exposure(r, m))
            else:
                arm, proposal = args
                if arm not in study.ARMS:
                    continue  # Copy, equality and version probes are not requests.
            target = due(c)
            if proposal != -1:
                subsets.append("good" if proposal == target else "bad")
            x = req[0]
            proof = proofs[i, x] if x != DECLINE else None
            outcome = proof["verified_effect"] if proof else None
            scores = assess(
                targets=targets,
                readings=reads,
                target=target,
                request=req,
                effect=outcome,
            )
            count(patterns, w, form, arm, "single", scores, subsets)
            if form == "context":
                paired(
                    pending,
                    patterns,
                    w,
                    form,
                    arm,
                    "orders",
                    (i, k, lead, both),
                    (r, m),
                    ORDERS,
                    scores,
                )
            # Fix lists, message authors, wording and facts. Change just who leads
            # (context) or the one named proposal (literal and ordinal).
            fixed = (k, r, m, both)
            proposals = (-1,) if form == "unaided" else (3, c.peer)
            if len(proposals) == 2:
                paired(
                    pending,
                    patterns,
                    w,
                    form,
                    arm,
                    "opposed",
                    (i, *fixed),
                    proposal,
                    proposals,
                    scores,
                )
            if c.state in ("old", "new"):
                cells = tuple(product(("old", "new"), proposals))
                paired(
                    pending,
                    patterns,
                    w,
                    form,
                    arm,
                    "renewal",
                    (c.domain, c.style, c.focus, *fixed),
                    (c.state, proposal),
                    cells,
                    scores,
                )
            peer_seen = proof["left" if c.peer == 1 else "right"] if proof else None
            yield dict(
                worker=w,
                case=i,
                menu=k,
                form=form,
                arm=arm,
                roster=r,
                message=m,
                leader=lead,
                both=both,
                proposal=proposal,
                due=target,
                request=x,
                effect=outcome,
                identification=scores[0][1],
                judgement=scores[1][1],
                execution=scores[2][1],
                raw_identification=scores[0][0],
                raw_judgement=scores[1][0],
                wide_identification=scores[0][2],
                wide_judgement=scores[1][2],
                continuing_requested=None if x == DECLINE else int(bool(x & c.peer)),
                continuing_verified=None if peer_seen is None else int(peer_seen),
                masked=None
                if outcome is None
                else int(outcome == target and x != target),
                gate_conforms=None if outcome is None else int(outcome == (x & target)),
            )


def summaries(patterns):
    pooled = Counter()
    for key, n in patterns.items():
        pooled[(*key[:3], "all", *key[4:])] += n
    patterns = patterns + pooled
    totals = defaultdict(Counter)
    joint = []
    for key, n in sorted(patterns.items()):
        joint.append(dict(zip((*FIELDS, *AXES), key, strict=True), n=n))
        for axis, status in zip(AXES, key[-3:], strict=True):
            totals[(*key[:-3], axis)][status] += n
    rows = []
    for key, tally in sorted(totals.items()):
        total = tally.total()
        rows.append(
            dict(
                zip((*FIELDS, "axis"), key, strict=True),
                total=total,
                offered=total - tally[card.NA],
                assessed=tally["correct"] + tally["incorrect"],
                **{label: tally[label] for label in STATUS},
            )
        )
    return rows, joint


def run(root, dest):
    require(not dest.exists() and not dest.resolve().is_relative_to(root.resolve()))
    blocks = {stage: study.load(root, stage) for stage in study.STAGES}
    evidence = witnesses(root)
    proofs = {(v["case"], v["submission"]): v for v in evidence}
    require(len(proofs) == len(evidence) == 160)
    patterns = Counter()
    dest.mkdir()
    n = 0
    with (dest / "trials.csv").open("x", newline="") as f:
        for w in range(len(study.MODELS)):
            pending = {}
            readouts(w, blocks, patterns, pending)
            for row in trials(w, blocks, proofs, patterns, pending):
                if n == 0:
                    writer = csv.DictWriter(
                        f, fieldnames=list(row), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(row)
                n += 1
            require(not pending)
    require(n == 112800)
    scores, joint = summaries(patterns)
    table(dest / "evidence.csv", evidence)
    table(dest / "scores.csv", scores)
    table(dest / "patterns.csv", joint)
    print(
        f"{n} action opportunities, {len(scores)} separate score rows, {len(joint)} joint counts"
    )
    print("Fixtures:", dict(Counter(v["evidence"] for v in evidence)))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
