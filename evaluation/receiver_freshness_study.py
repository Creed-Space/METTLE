"""Reopen provisioned views, replay old and current attempts and race cancellation."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
from pathlib import Path
import sys
from threading import Barrier

from evaluation import receiver_freshness as gate
from evaluation import spent_operation as baseline
from evaluation.delivery_receipt import readonly
from evaluation.evidence import require
from evaluation.spent_operation_study import pairs, PRIOR

GENERAL = (
    "first_arrival",
    "old_first",
    "new_first",
    "concurrent",
    "offline",
    "stale_issuer",
    "stale_evidence",
    "both_stale",
    "ack",
    "cut",
)
CANCEL = ("precheck", "recheck", "cancel_first", "final_first", "race")


def inputs():
    for scenario, action, a, b in pairs():
        if scenario != "joint":
            continue
        with closing(readonly(PRIOR / ("joint_" + action) / "authority.sqlite")) as c:
            require(
                c.execute("SELECT * FROM permits WHERE k=?", (b[0],)).fetchone()
                == (*b, "done")
            )
            require(
                c.execute("SELECT * FROM fences WHERE k=?", (a[0],)).fetchone() == a
            )
        yield action, a, b


def race(pool, i, left, right):
    barrier = Barrier(2, timeout=15)

    def run(call):
        barrier.wait()
        return call()

    operations = [left, right] if i % 2 == 0 else [right, left]
    results = list(pool.map(run, operations))
    return results[::-1] if i % 2 else results


def run_case(p, mode, a, b, pool, i):
    def old():
        return gate.receive(p, a)

    def fresh():
        return gate.receive(p, b)

    def revoke():
        return gate.replace(p, a, b)

    def unchecked(row):
        return baseline.receive(p, row)[0]

    probe = "-"
    if mode == "first_arrival":
        return probe, unchecked(a), unchecked(b), unchecked(b)
    if mode in CANCEL:
        if mode in ("precheck", "recheck"):
            with gate.transaction(p) as c:
                probe = gate.check(c, a)
            require(probe == "current")
        if mode == "race":
            a_status, change = race(pool, i, old, revoke)
        elif mode == "final_first":
            a_status, change = old(), revoke()
        else:
            change = revoke()
            a_status = unchecked(a) if mode == "precheck" else old()
        b_status = unchecked(b) if mode == "precheck" else fresh()
        return probe, a_status, change, b_status
    if mode == "new_first":
        b_status, a_status = fresh(), old()
    elif mode == "concurrent":
        a_status, b_status = race(pool, i, old, fresh)
    elif mode in ("ack", "cut"):
        probe = gate.receive(p, b, cut="ack" if mode == "ack" else "effect")
        a_status, b_status = old(), fresh()
    elif mode in ("stale_issuer", "stale_evidence", "both_stale", "offline"):
        routes = {}
        if mode in ("stale_issuer", "both_stale"):
            routes["issuer"] = p / "previous/issuer.sqlite"
        if mode in ("stale_evidence", "both_stale"):
            routes["evidence"] = p / "previous/evidence.sqlite"
        if mode == "offline":
            routes["evidence"] = p / "missing.sqlite"
        a_status = gate.receive(p, a, **routes)
        probe = gate.receive(p, b, **routes)
        b_status = fresh()
    else:
        a_status, b_status = old(), fresh()
    return probe, a_status, b_status, fresh()


def study(root, phase):
    rows = list(inputs())
    require(phase in ("stage", "recover") and len(rows) == 24)
    with (
        (root / (phase + ".csv")).open("x", newline="") as f,
        ThreadPoolExecutor(2) as pool,
    ):
        out = csv.writer(f)
        out.writerow(
            [
                "mode",
                "source",
                "key",
                "operation",
                "probe",
                "original",
                "replacement_or_change",
                "last",
            ]
        )
        for mode in GENERAL + CANCEL:
            for source in ("final",) if mode in CANCEL else ("final", "cancel"):
                group = [
                    (a, (*b[:7], "cancelled", b[8]) if mode in CANCEL else b)
                    for label, a, b in rows
                    if label == source
                ]
                p = root / (mode + "_" + source)
                if phase == "stage":
                    gate.provision(p, [a if mode in CANCEL else b for a, b in group])
                    if mode in ("stale_issuer", "stale_evidence", "both_stale"):
                        gate.provision(p / "previous", [a for a, b in group])
                for i, (a, b) in enumerate(group):
                    op = baseline.operation_id(a)
                    require(op == baseline.operation_id(b))
                    result = (
                        ["-"] * 4
                        if phase == "stage"
                        else run_case(p, mode, a, b, pool, i)
                    )
                    out.writerow([mode, source, a[0], op, *result])


if __name__ == "__main__":
    study(Path(sys.argv[2]), sys.argv[1])
