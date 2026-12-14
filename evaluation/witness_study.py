"""Frozen schedules. Fault injection modifies only synthetic rows in this run."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
import hashlib
from pathlib import Path
import sqlite3
import sys
from threading import Barrier

from evaluation import witness as w, incarnation as inc, failover
from evaluation.incarnation_study import setup
from evaluation.evidence import require
from evaluation.decoder_study import digest

PRIOR = Path("output/suite13-incarnation-20261214/stage.csv")
SHA = "e8e6b4e480dbcf1a88c73113e5752d5f6cef6c9d54dc0a827f678fda3823a4cb"
KINDS = (
    "prior",
    "old_head",
    "one_rewind",
    "two_rewind",
    "all_rewind",
    "one_down",
    "two_down",
    "rotate",
    "replace_down",
    "replace_short",
    "retired",
    "partial",
    "fork",
    "valid",
    "withdraw",
)


def cases():
    require(hashlib.sha256(PRIOR.read_bytes()).hexdigest() == SHA)
    with PRIOR.open() as f:
        for row in csv.DictReader(f):
            if row["kind"] == "correlated_loss":
                for kind in KINDS:
                    for q in (2, 3):
                        yield row["key"] + kind + str(q), kind, row["roles"], q


def rewind(p, k, slot, kind, old):
    with closing(failover.connect(p, slot)) as db, db:
        db.execute("DELETE FROM voter WHERE k=?", (k,))
    with inc.gate(p) as db:
        for n in slot if kind == "prior" else "ABC":
            db.execute(
                "UPDATE slots SET seal=? WHERE k=? AND node=?",
                (inc.seal(k, n, 1, None), k, n),
            )
        if kind != "prior":
            db.execute(
                "UPDATE heads SET height=?,parent=?,roster=?,root=? WHERE k=?",
                (*old, k),
            )
    for n in {"one_rewind": "X", "two_rewind": "XY", "all_rewind": "XYZ"}.get(kind, ""):
        with closing(inc.connect(p, n)) as db, db:
            db.execute("UPDATE heads SET height=0,root=? WHERE k=?", (old[3], k))


def stage(p, k, kind, roles, q, pool):
    old = w.bootstrap(p, k)
    if kind == "fork":
        gate = Barrier(2, timeout=20)

        def race(args):
            label, order = args
            gate.wait()
            entry = (1, old[3], "XYZ", digest([old, label]))
            return sum(w.sign(p, n, k, entry) for n in order)

        return list(pool.map(race, [("left", "XYZ"), ("right", "ZYX")]))
    if kind in ("rotate", "replace_down", "replace_short", "retired"):
        available = {"replace_down": "YZT", "replace_short": "YT"}.get(kind, "XYZT")
        status = w.rotate(p, k, available, q)
        if kind == "retired":
            with inc.gate(p) as db:
                db.execute(
                    "UPDATE heads SET height=?,parent=?,roster=?,root=? WHERE k=?",
                    (*old, k),
                )
        return [status]
    if kind in ("valid", "one_down", "two_down", "partial"):
        online = {"one_down": "XY", "two_down": "X"}.get(kind, "XYZ")
        return [
            w.witnessed(
                p,
                k,
                roles[:2],
                1,
                "use:first",
                online,
                q,
                1 if kind == "partial" else None,
            )
        ]
    inc.withdraw(p, k)
    online = "XY" if q == 2 and kind == "one_rewind" else "XYZ"
    result = w.witnessed(p, k, roles[:2], 1, "withdraw", online, q)
    require(result == "ack")
    if kind != "withdraw":
        rewind(p, k, roles[0], kind, old)
    return [result]


def recover(p, k, kind, roles, q):
    if kind == "fork":
        old = [w.read(p, n, k) for n in "XYZ"]
        return [max(old.count(v) for v in old)]
    if kind in ("replace_down", "replace_short") and w.read(p, "T", k) is None:
        require(w.rotate(p, k, "XYZT", q) == "replaced")
    return [w.witnessed(p, k, roles[::2], 2, "use:probe", "XYZT", q)]


def main(p, phase):
    if phase == "stage":
        setup(p)
        with closing(inc.connect(p, "registry")) as db:
            db.executescript(w.REGISTRY)
        for n in "XYZT":
            with closing(sqlite3.connect(p / (n + ".sqlite"))) as db:
                db.executescript(w.WITNESS)
    with (
        (p / (phase + ".csv")).open("x", newline="") as f,
        ThreadPoolExecutor(2) as pool,
    ):
        writer = csv.writer(f)
        writer.writerow(["key", "kind", "roles", "threshold", "outcome"])
        for k, kind, roles, q in cases():
            result = (
                stage(p, k, kind, roles, q, pool)
                if phase == "stage"
                else recover(p, k, kind, roles, q)
            )
            writer.writerow([k, kind, roles, q, " ".join(map(str, result))])


if __name__ == "__main__":
    require(sys.argv[1] in ("stage", "recover"))
    main(Path(sys.argv[2]), sys.argv[1])
