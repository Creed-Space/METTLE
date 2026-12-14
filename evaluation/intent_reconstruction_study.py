"""Pair prior disagreements and stress agreement with obsolete downstream snapshots."""

import csv
from pathlib import Path
import sys
from evaluation import intent_reconstruction as g
from evaluation.sender_intent_study import stage
from evaluation.epoch_witness import locked
from evaluation.evidence import require
from evaluation.receiver_freshness_study import inputs

PRIOR = Path("output/suite13-sender-intent-20261214/recover.csv")
PAIRED = ("sender_reset", "sender_receiver", "sender_online")
MODES = (*PAIRED, "fork", "all_reset", "stale_next", "digest_reset", "missing_digest")


def setup(p, mode, rows):
    stage(p, mode if mode in (*PAIRED, "all_reset") else "sender_reset", rows)
    if mode == "fork":
        with locked(p / "minimum.sqlite") as c:
            for a, b in rows:
                fork = (*b[:6], "other-ticket", *b[7:])
                c.execute(
                    "UPDATE minimum SET binding=? WHERE op=?",
                    (g.s.encode(fork), g.s.operation_id(a)),
                )
    latest = [
        (*b[:8], 2) if mode in ("stale_next", "digest_reset") else b for a, b in rows
    ]
    g.witness(p, latest)
    if mode == "digest_reset":
        g.witness(p / "old", [b for a, b in rows])
        (p / "digest.sqlite").rename(p / "advanced_digest.sqlite")
        (p / "old/digest.sqlite").rename(p / "digest.sqlite")
    if mode == "missing_digest":
        (p / "digest.sqlite").rename(p / "offline.sqlite")


def probe(p, arm, mode, a, b):
    anchored = arm == "anchored"
    op = g.s.operation_id(a)
    outcome = g.restore(p, op, anchored=anchored)
    old = g.spend(
        p,
        a,
        anchored=anchored,
        issuer=p / "old/issuer.sqlite",
        evidence=p / "old/evidence.sqlite",
    )
    result = g.spend(p, b, anchored=anchored)
    require(old == "held")
    if outcome == "restored":
        require(result == "accepted" and g.spend(p, b, anchored=anchored) == "retry")
    else:
        require(result == "held")
    latest = 2 if mode in ("stale_next", "digest_reset") else 1
    return outcome, old, result, latest


def run(root, phase):
    data = list(inputs())
    with PRIOR.open() as f:
        prior = [
            (x["mode"], x["action"], x["operation"])
            for x in csv.DictReader(f)
            if x["automatic"] == "disagreement"
        ]
    require(
        len(set(prior)) == 72
        and sorted(prior)
        == sorted((m, k, g.s.operation_id(a)) for m in PAIRED for k, a, b in data)
    )
    require(phase in ("stage", "recover"))
    results = []
    for arm in ("agreement", "anchored"):
        for mode in MODES:
            for kind in ("cancel", "final"):
                rows = [(a, b) for k, a, b in data if k == kind]
                p = root / f"{arm}_{mode}_{kind}"
                if phase == "stage":
                    setup(p, mode, rows)
                else:
                    for a, b in rows:
                        results.append(
                            (
                                arm,
                                mode,
                                kind,
                                g.s.operation_id(a),
                                *probe(p, arm, mode, a, b),
                            )
                        )
    if results:
        with (root / "results.csv").open("x") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(
                "arm mode action operation restoration original successor latest".split()
            )
            w.writerows(results)
    print(phase, len(data) * 2 * len(MODES))


if __name__ == "__main__":
    run(Path(sys.argv[2]), sys.argv[1])
