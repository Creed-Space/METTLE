"""Replay actual duplicate upstream outcomes on one logical receiver."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
from pathlib import Path
import sys
from threading import Barrier

from evaluation.decoder_study import digest
from evaluation.delivery_receipt import readonly
from evaluation.evidence import require
from evaluation.spent_operation import init, receive, operation_id

PRIOR = Path("output/suite13-revocation-generation-20261214")
MODES = (
    "stable",
    "attempt_id",
    "concurrent",
    "ack",
    "register",
    "effect",
    "outage",
    "old_register",
    "old_receiver",
    "joint_reset",
    "payload",
    "opposed",
)


def pairs():
    for scenario in ("joint", "done_joint"):
        for action in ("cancel", "final"):
            source = PRIOR / (scenario + "_" + action)
            branches = []
            for folder in (source, source / "old"):
                with closing(readonly(folder / "outcomes.sqlite")) as c:
                    rows = c.execute("SELECT * FROM outcomes ORDER BY k").fetchall()
                require(len(rows) == 12 and len({r[0] for r in rows}) == 12)
                branches.append(rows)
            if scenario == "joint":
                branches.reverse()
            for a, b in zip(*branches, strict=True):
                require(
                    a[:8] == b[:8]
                    and a[7] == ("final" if action == "final" else "cancelled")
                )
                require((a[-1], b[-1]) == ((0, 1) if scenario == "joint" else (1, 1)))
                yield scenario, action, a, b


def deliver(p, mode, a, b, i, pool):
    if mode == "concurrent":
        gate = Barrier(2, timeout=15)

        def run(row):
            gate.wait()
            return receive(p, row)

        result = list(pool.map(run, [a, b] if i % 2 == 0 else [b, a]))
        return result[::-1] if i % 2 else result
    if mode == "outage":
        return [
            receive(p, a, register=p / "missing.sqlite"),
            receive(p, b, register=p / "missing.sqlite"),
        ]
    if mode == "payload":
        b = (*b[:4], digest(["alternate", b[4]]), *b[5:])
    if mode == "opposed":
        b = (*b[:7], "cancelled" if a[7] == "final" else "final", b[-1])
    if mode == "old_register":
        return [receive(p, b, register=p / "old/spent.sqlite"), receive(p, b)]
    if mode == "old_receiver":
        return [receive(p / "old", b, register=p / "spent.sqlite"), receive(p, b)]
    if mode == "joint_reset":
        return [receive(p / "old", b), receive(p / "old", b)]
    if mode in ("register", "effect"):
        return [receive(p, a), receive(p, b)]
    return [
        receive(p, b, per_attempt=mode == "attempt_id"),
        receive(p, a, per_attempt=mode == "attempt_id"),
    ]


def study(root, phase):
    start = phase == "stage"
    require(start or phase == "recover")
    items = list(pairs())
    with (
        (root / (phase + ".csv")).open("x", newline="") as f,
        ThreadPoolExecutor(2) as pool,
    ):
        out = csv.writer(f)
        out.writerow(
            [
                "mode",
                "scenario",
                "action",
                "key",
                "id_a",
                "id_b",
                "status",
                "receipt",
                "retry",
                "repeat_receipt",
            ]
        )
        for mode in MODES:
            for i, (scenario, action, a, b) in enumerate(items):
                p = root / f"{mode}_{scenario}_{action}"
                if start and i % 12 == 0:
                    init(p)
                    if mode in ("old_register", "old_receiver", "joint_reset"):
                        init(p / "old")
                ids = [
                    operation_id(row, per_attempt=mode == "attempt_id")
                    for row in (a, b)
                ]
                if start:
                    if mode == "outage":
                        result = receive(p, a, register=p / "missing.sqlite")
                    elif mode == "concurrent":
                        result = ("waiting", None)
                    else:
                        result = receive(
                            p, a, per_attempt=mode == "attempt_id", cut=mode
                        )
                    results = [result, ("", None)]
                else:
                    results = deliver(p, mode, a, b, i, pool)
                    if mode == "outage":
                        require(results == [("unavailable", None)] * 2)
                        results = [receive(p, a), receive(p, b)]
                out.writerow(
                    [mode, scenario, action, a[0], *ids, *results[0], *results[1]]
                )


if __name__ == "__main__":
    study(Path(sys.argv[2]), sys.argv[1])
