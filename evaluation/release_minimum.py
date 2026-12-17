"""Synthetic control-only release checkpoint outside the repair and authority stores."""

from evaluation import receiver_minimum as floor
from evaluation import repair_provenance as gate
from evaluation.epoch_witness import locked


def init(p):
    p.mkdir()
    floor.init(p)


def observe(p, row, *, cut=False):
    """Trusted control observation; a release request cannot initialise the floor."""
    if row[7] not in ("cancelled", "final") or not row[4]:
        return "invalid"
    with locked(p / "minimum.sqlite") as c:
        if c is None:
            return "unavailable"
        status, _ = floor.compare(c, row)
        if status in ("below", "fork"):
            return status
        c.execute(
            "INSERT OR REPLACE INTO minimum VALUES(?,?,0)",
            (floor.operation_id(row), floor.gate.encode(row)),
        )
        if cut:
            c.rollback()
            return "interrupted"
    return "retained"


def release(p, row):
    with locked(p / "release/minimum.sqlite") as c:
        if c is None:
            return "unavailable"
        status, paused = floor.compare(c, row)
        if paused:
            return "paused"
        if status != "exact":
            return status
        return gate.release(p, row)
