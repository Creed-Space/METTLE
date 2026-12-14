"""Reopen after faults, attempt intent-only recovery, then allow trusted request retry."""

import csv
from pathlib import Path
import sys
from evaluation import sender_intent as s
from evaluation.evidence import require
from evaluation.receiver_freshness_study import inputs
from evaluation.revocation_barrier_study import provision
from evaluation.revocation_barrier import enrol

PRIOR = Path("output/suite13-dual-authorisation-20261214/stage.csv")
RESETS = {
    "joint_reset": "ro",
    "receiver_cut_reset": "r",
    "online_cut_reset": "o",
    "sender_reset": "s",
    "sender_receiver": "sr",
    "sender_online": "so",
    "all_reset": "sro",
    "intent_only_reset": "s",
}
FILES = {"s": "intent.sqlite", "r": "minimum.sqlite", "o": "online.sqlite"}
MODES = (
    *RESETS,
    "timely",
    "upstream_drop",
    "lost_ack",
    "precommit",
    "offline",
    "unchanged",
)
EXPOSED = ("all_reset", "intent_only_reset", "precommit")


def stage(p, mode, rows):
    resets = RESETS.get(mode, "")
    originals = [a for a, b in rows]
    provision(p, "online", "receiver_reset" if "r" in resets else "timely", rows)
    s.init(p, originals)
    if "s" in resets:
        s.init(p / "old", originals)
    if "o" in resets:
        enrol(p / "old", originals)
    for a, b in rows:
        if mode == "unchanged":
            status = "none"
            continue
        cut = {"precommit": "commit", "lost_ack": "ack"}.get(mode)
        status = s.record(p, a, b, cut=cut)
        require(
            status
            == {None: "retained", "commit": "interrupted", "ack": "ack_lost"}[cut]
        )
        if cut or mode in ("upstream_drop", "intent_only_reset"):
            continue
        interrupt = "cut" in mode
        status = s.dispatch(
            p,
            s.operation_id(a),
            receiver_first=mode.startswith("receiver"),
            interrupt=interrupt,
        )
        require(status == ("pending" if interrupt else "confirmed"))
    for key in resets:
        name = FILES[key]
        (p / name).rename(p / ("advanced_" + name))
        (p / "old" / name).rename(p / name)
    if mode in ("offline", "unchanged"):
        (p / "intent.sqlite").rename(p / "offline.sqlite")
    return status


def probe(p, mode, status, a, b):
    views = dict(issuer=p / "old/issuer.sqlite", evidence=p / "old/evidence.sqlite")
    old = s.spend(p, a, **views)
    valid = old if status == "none" else "withheld"
    if status == "confirmed":
        valid = s.spend(p, b)
    if mode in ("offline", "unchanged"):
        require(old == valid == "unavailable" and not (p / "intent.sqlite").exists())
    require((old == "accepted") == (mode in EXPOSED))
    require((valid == "accepted") == (mode == "timely"))
    return status, old, valid


def recover(p, mode, a, b):
    op = s.operation_id(a)
    auto = s.dispatch(p, op)
    status = auto
    if auto != "confirmed" and mode != "unchanged":
        status = s.record(p, a, b)
        if status == "retained":
            status = s.dispatch(p, op)
    expected = (
        "terminal"
        if mode in EXPOSED
        else "original"
        if mode == "unchanged"
        else "confirmed"
    )
    require(status == expected)
    winner = b if status == "confirmed" else a
    views = (
        {}
        if winner == b
        else dict(issuer=p / "old/issuer.sqlite", evidence=p / "old/evidence.sqlite")
    )
    result = s.spend(p, winner, **views)
    require(result == ("retry" if mode in EXPOSED or mode == "timely" else "accepted"))
    require(s.spend(p, winner, **views) == "retry")
    return auto, status, result, winner[8]


def run(root, phase):
    data = list(inputs())
    with PRIOR.open() as f:
        failures = [
            (x["mode"], x["action"], x["operation"])
            for x in csv.DictReader(f)
            if x["original"] == "accepted"
        ]
    require(
        len(set(failures)) == 96
        and sorted(failures)
        == sorted(
            (m, k, s.operation_id(a))
            for m in (
                "joint_reset",
                "online_cut_reset",
                "receiver_cut_reset",
                "upstream_drop",
            )
            for k, a, b in data
        )
    )
    require(phase in ("stage", "recover"))
    staging = phase == "stage"
    fields = "status original valid" if staging else "automatic outcome result winner"
    with (root / (phase + ".csv")).open("x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("mode action operation " + fields).split())
        for mode in MODES:
            for kind in ("cancel", "final"):
                rows = [(a, b) for k, a, b in data if k == kind]
                p = root / f"{mode}_{kind}"
                if staging:
                    status = stage(p, mode, rows)
                elif mode in ("offline", "unchanged"):
                    (p / "offline.sqlite").rename(p / "intent.sqlite")
                for a, b in rows:
                    result = (
                        probe(p, mode, status, a, b)
                        if staging
                        else recover(p, mode, a, b)
                    )
                    w.writerow([mode, kind, s.operation_id(a), *result])
                f.flush()
    print(phase, len(data) * len(MODES))


if __name__ == "__main__":
    run(Path(sys.argv[2]), sys.argv[1])
