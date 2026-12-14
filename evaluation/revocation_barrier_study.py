"""Paired fault schedules. The legacy issuer and evidence always agree with the grant."""

import csv
from contextlib import closing
from pathlib import Path
import sys

from evaluation import revocation_barrier as r
from evaluation.delivery_receipt import readonly
from evaluation.evidence import require
from evaluation.receiver_freshness_study import inputs

MODES = (
    "timely",
    "delay",
    "drop",
    "lost_ack",
    "replay",
    "partition",
    "unchanged",
    "receiver_reset",
    "authority_reset",
    "upstream_drop",
)
PRIOR = Path("output/suite13-receiver-minimum-20261214/recover.csv")


def provision(p, arm, mode, rows):
    old = [a for a, b in rows]
    r.rx.gate.provision(p, [b for a, b in rows])
    r.rx.gate.provision(p / "old", old)
    r.rx.init(p)
    for a in old:
        require(r.rx.sync(p, a) == "retained")
    if arm == "online":
        r.enrol(p, old)
    if mode == "receiver_reset":
        r.rx.init(p / "old")
        for a in old:
            require(r.rx.sync(p / "old", a) == "retained")
    if mode == "authority_reset" and arm == "online":
        r.enrol(p / "old", old)


def request(p, arm, mode, a, b):
    if mode == "unchanged":
        return "none"
    if mode == "upstream_drop" or (
        arm == "barrier" and mode in ("delay", "drop", "partition")
    ):
        return "pending"
    ack = r.acknowledge(p, arm, a, b)
    require(r.confirmed(ack, b))
    if mode == "lost_ack":
        return "pending"
    if mode == "replay":
        ack = r.encode(a)
    return "confirmed" if r.confirmed(ack, b) else "pending"


def probe(p, arm, mode, a, b, status):
    connected = mode not in ("partition", "unchanged")
    views = dict(issuer=p / "old/issuer.sqlite", evidence=p / "old/evidence.sqlite")
    first = r.spend(p, arm, a, connected=connected, **views)
    if status == "none":
        valid = first
        outcome = "none"
        last = r.spend(p, arm, a, **views)
    else:
        valid = (
            r.spend(p, arm, b, connected=connected)
            if status == "confirmed"
            else "withheld"
        )
        outcome = status
        if status == "pending" and mode != "drop":
            ack = r.acknowledge(p, arm, a, b)
            outcome = "confirmed" if r.confirmed(ack, b) else ack
        last = r.spend(p, arm, b) if outcome == "confirmed" else "withheld"
    op = r.operation_id(a)
    with closing(readonly(p / "receiver.sqlite")) as c:
        binding = c.execute("SELECT binding FROM accepted WHERE op=?", (op,)).fetchone()
    winner = a if first == "accepted" or status == "none" else b
    require(binding == (r.encode(winner),))
    require(r.spend(p, arm, winner, **(views if winner == a else {})) == "retry")
    return first, valid, outcome, last, winner[8]


def run(root):
    data = list(inputs())
    with PRIOR.open() as f:
        prior = [
            (x["action"], x["operation"])
            for x in csv.DictReader(f)
            if x["mode"] == "silent" and x["obsolete"] == "accepted"
        ]
    require(
        len(set(prior)) == 24
        and sorted(prior) == sorted((kind, r.operation_id(a)) for kind, a, b in data)
    )
    with (root / "results.csv").open("x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "arm mode action operation status original valid outcome last winner".split()
        )
        for arm in ("barrier", "online"):
            for mode in MODES:
                for kind in ("cancel", "final"):
                    rows = [(a, b) for k, a, b in data if k == kind]
                    p = root / f"{arm}_{mode}_{kind}"
                    provision(p, arm, mode, rows)
                    states = [request(p, arm, mode, a, b) for a, b in rows]
                    if mode == "receiver_reset" or (
                        mode == "authority_reset" and arm == "online"
                    ):
                        name = (
                            "minimum.sqlite"
                            if mode == "receiver_reset"
                            else "online.sqlite"
                        )
                        (p / name).rename(p / "advanced.sqlite")
                        (p / "old" / name).rename(p / name)
                    for (a, b), status in zip(rows, states, strict=True):
                        result = probe(p, arm, mode, a, b, status)
                        w.writerow(
                            [arm, mode, kind, r.operation_id(a), status, *result]
                        )
                    f.flush()


if __name__ == "__main__":
    run(Path(sys.argv[1]))
