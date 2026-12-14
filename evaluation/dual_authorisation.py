"""Synthetic dual fence. Lock order: online, receiver minimum, spent and legacy views."""

from evaluation import revocation_barrier as r
from evaluation.epoch_witness import locked


def matches(p, row):
    with locked(p / "online.sqlite") as authority:
        if authority is None or not r.current(authority, row):
            return False
        with locked(p / "minimum.sqlite") as floor:
            return floor is not None and r.rx.compare(floor, row) == ("exact", False)


def update(p, a, b, *, receiver_first=False, interrupt=False):
    if (
        a[:5] != b[:5]
        or b[5] < a[5]
        or b[8] != a[8] + 1
        or b[7] not in ("final", "cancelled")
    ):
        return "invalid"
    steps = ("barrier", "online") if receiver_first else ("online", "barrier")
    for arm in steps:
        ack = r.acknowledge(p, arm, a, b)
        if not r.confirmed(ack, b):
            return ack
        if interrupt:
            return "pending"
    return "confirmed" if matches(p, b) else "pending"


def spend(p, row, *, connected=True, **views):
    if not connected:
        return "offline"
    with locked(p / "online.sqlite") as authority:
        if authority is None:
            return "unavailable"
        if not r.current(authority, row):
            return "obsolete"
        return r.rx.receive(p, row, **views)
