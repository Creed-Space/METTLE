"""Stage faults, then reopen for automatic repair from the original control request."""

import csv
from pathlib import Path
import sys
from evaluation import dual_authorisation as d
from evaluation.evidence import require
from evaluation.receiver_freshness_study import inputs
from evaluation.revocation_barrier_study import provision

PRIOR = Path("output/suite13-revocation-barrier-20261214/results.csv")
MODES = (
    "timely",
    "receiver_reset",
    "online_reset",
    "joint_reset",
    "receiver_cut",
    "online_cut",
    "receiver_cut_reset",
    "online_cut_reset",
    "lost_ack",
    "upstream_drop",
    "partition",
    "unchanged",
)
EXPOSED = ("joint_reset", "receiver_cut_reset", "online_cut_reset", "upstream_drop")


def stage(p, mode, rows):
    reset_rx = mode in ("receiver_reset", "receiver_cut_reset", "joint_reset")
    reset_online = mode in ("online_reset", "online_cut_reset", "joint_reset")
    provision(p, "online", "receiver_reset" if reset_rx else "timely", rows)
    if reset_online:
        d.r.enrol(p / "old", [a for a, b in rows])
    for a, b in rows:
        if mode in ("unchanged", "upstream_drop"):
            continue
        cut = "cut" in mode
        status = d.update(
            p, a, b, receiver_first=mode.startswith("receiver"), interrupt=cut
        )
        require(status == ("pending" if cut else "confirmed"))
    for reset, name in [(reset_rx, "minimum.sqlite"), (reset_online, "online.sqlite")]:
        if reset:
            (p / name).rename(p / ("advanced_" + name))
            (p / "old" / name).rename(p / name)
    if mode == "unchanged":
        return "none"
    if "cut" in mode or mode in ("lost_ack", "upstream_drop"):
        return "pending"
    return "confirmed"


def probe(p, mode, status, a, b):
    views = dict(issuer=p / "old/issuer.sqlite", evidence=p / "old/evidence.sqlite")
    offline = mode in ("partition", "unchanged")
    rounds = 100 if offline else 1
    for _ in range(rounds):
        old = d.spend(p, a, connected=not offline, **views)
        valid = old if status == "none" else "withheld"
        if status == "confirmed":
            valid = d.spend(p, b, connected=not offline)
        if offline:
            require(old == valid == "offline")
    require((old == "accepted") == (mode in EXPOSED))
    require((valid == "accepted") == (mode == "timely"))
    return old, valid, rounds


def recover(p, mode, a, b):
    views = dict(issuer=p / "old/issuer.sqlite", evidence=p / "old/evidence.sqlite")
    if mode == "unchanged":
        status = "none"
    elif d.matches(p, b):
        status = "confirmed"
    else:
        status = d.update(p, a, b)
    require(
        status
        == (
            "terminal"
            if mode in EXPOSED
            else "none"
            if mode == "unchanged"
            else "confirmed"
        )
    )
    winner = b if status == "confirmed" else a
    kwargs = {} if winner == b else views
    result = d.spend(p, winner, **kwargs)
    require(result == ("retry" if mode in EXPOSED or mode == "timely" else "accepted"))
    require(d.spend(p, winner, **kwargs) == "retry")
    return status, result, winner[8]


def run(root, phase):
    data = list(inputs())
    with PRIOR.open() as f:
        keys = [
            (x["action"], x["operation"])
            for x in csv.DictReader(f)
            if x["arm"] == "online" and x["mode"] == "timely"
        ]
    require(
        len(set(keys)) == 24
        and sorted(keys) == sorted((k, d.r.operation_id(a)) for k, a, b in data)
    )
    require(phase in ("stage", "recover"))
    staging = phase == "stage"
    fields = "status original valid rounds" if staging else "outcome result winner"
    with (root / (phase + ".csv")).open("x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("mode action operation " + fields).split())
        for mode in MODES:
            for kind in ("cancel", "final"):
                rows = [(a, b) for k, a, b in data if k == kind]
                p = root / f"{mode}_{kind}"
                if staging:
                    status = stage(p, mode, rows)
                for a, b in rows:
                    result = (
                        (status, *probe(p, mode, status, a, b))
                        if staging
                        else recover(p, mode, a, b)
                    )
                    w.writerow([mode, kind, d.r.operation_id(a), *result])
                f.flush()
    print(phase, len(data) * len(MODES))


if __name__ == "__main__":
    run(Path(sys.argv[2]), sys.argv[1])
