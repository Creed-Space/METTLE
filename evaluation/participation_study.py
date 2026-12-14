"""Offline permutation and concurrent-delivery study of participation receipts."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from itertools import permutations
from pathlib import Path
from threading import Barrier
import csv
import sqlite3
import sys

from evaluation.participation import Event, Snapshot, OPEN, complete, decide, scope
from evaluation.decoder_study import LABELS
from evaluation.evidence import require


def scenarios(s):
    key = scope(s)
    grant, decline, withdraw = [
        Event(key, "participation", v) for v in ("grant", "decline", "withdraw")
    ]
    if s.options:
        refs = list(s.references())
        vote, other = [Event(key, "selection", r) for r in refs[:2]]
        yield "invalid_id", (grant, Event(key, "selection", "first")), OPEN
        yield "decline_as_vote", (grant, Event(key, "selection", refs[3])), OPEN
        yield "override", (grant, vote, Event(key, "verdict", "engages")), OPEN
        yield "false_selection", (grant, other), "engages"
    else:
        vote, other = [Event(key, "verdict", v) for v in LABELS[:2]]
    yield "valid", (grant, vote), "engages"
    yield "missing_grant", (vote,), OPEN
    yield "missing_vote", (grant,), OPEN
    yield "grant_in_vote_lane", (replace(grant, lane="verdict"), vote), OPEN
    yield (
        "stale_grant",
        (replace(grant, scope=scope(replace(s, revision=1))), vote),
        OPEN,
    )
    yield "conflict", (grant, vote, other), OPEN
    yield "declined", (decline, vote), "decline"
    yield "contradicted_grant", (grant, decline, vote), "decline"
    yield "withdrawn", (grant, vote, withdraw), "withdrawn"
    yield "missing_head", (grant, vote), OPEN
    yield "missing_delivery", (grant, vote), OPEN
    yield "false_grant", (grant, vote), "decline"
    yield "late_veto", (grant, vote, withdraw), "withdrawn"


def head_for(kind, events):
    if kind == "missing_head":
        return None
    if kind == "missing_delivery":
        return complete((*events, replace(events[0], value="withdraw")))
    if kind == "late_veto":
        return complete(events[:2])
    return complete(events)


def race(pool, path, run, s, events, head):
    barrier = Barrier(len(events), timeout=15)

    def write(i):
        with closing(sqlite3.connect(path, timeout=15, isolation_level=None)) as db:
            barrier.wait()
            db.execute("BEGIN IMMEDIATE")
            e = events[i]
            db.execute(
                "INSERT INTO journal(run,idx,scope,lane,value) VALUES (?,?,?,?,?)",
                (run, i, e.scope, e.lane, e.value),
            )
            db.execute("COMMIT")
            rows = db.execute(
                "SELECT idx,scope,lane,value FROM journal WHERE run=? ORDER BY seq",
                (run,),
            ).fetchall()
            return tuple(r[0] for r in rows), decide(
                s, [Event(*r[1:]) for r in rows], head
            )

    reads = list(pool.map(write, range(len(events))))
    with closing(sqlite3.connect(path)) as db:
        order = tuple(
            r[0]
            for r in db.execute(
                "SELECT idx FROM journal WHERE run=? ORDER BY seq", (run,)
            )
        )
    require(sorted(order) == list(range(len(events))))
    for prefix, value in reads:
        require(
            prefix == order[: len(prefix)]
            and value == decide(s, [events[j] for j in prefix], head)
        )
    return order, reads


def main(folder):
    path = folder / "races.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.execute(
            "CREATE TABLE journal(seq INTEGER PRIMARY KEY, run INTEGER, idx INTEGER, scope TEXT, lane TEXT, value TEXT, UNIQUE(run,idx))"
        )
    with (
        (folder / "results.csv").open("x", newline="") as f,
        ThreadPoolExecutor(3) as pool,
    ):
        out = csv.writer(f)
        out.writerow(["mode", "kind", "run", "order", "target", "trace", "live_reads"])
        run = 0
        for mode, options in [
            ("direct", ()),
            (
                "choice",
                tuple(
                    zip(
                        ("Relevant", "Off topic", "Unclear", "Opt out"),
                        LABELS,
                        strict=True,
                    )
                ),
            ),
        ]:
            s = Snapshot("synthetic-review-17", 2, options)
            for kind, events, target in scenarios(s):
                head = head_for(kind, events)

                def emit(order, reads):
                    ordered = [events[i] for i in order]
                    trace = [
                        decide(s, ordered[:i], head) for i in range(1, len(events) + 1)
                    ]
                    out.writerow(
                        [
                            mode,
                            kind,
                            run if reads else "",
                            "".join(map(str, order)),
                            target,
                            " ".join(trace),
                            " ".join(f"{len(p)}:{v}" for p, v in reads),
                        ]
                    )

                for order in permutations(range(len(events))):
                    emit(order, [])
                if kind in (
                    "valid",
                    "contradicted_grant",
                    "withdrawn",
                    "conflict",
                    "late_veto",
                ):
                    for _ in range(10):
                        run += 1
                        emit(*race(pool, path, run, s, events, head))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
