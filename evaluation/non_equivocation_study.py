"""Replay archived sibling proposals, then test recovery and membership handoff."""

from contextlib import closing, ExitStack
import csv
from itertools import product
from pathlib import Path
import sqlite3
import sys

from evaluation.evidence import require
from evaluation.non_equivocation import init, connect, vote, certify, state
from evaluation.decoder_study import digest

PRIOR = Path("output/suite13-witness-20261214")
MODES = ("intact", "rewind_tip", "missing_history", "full_restore")
TARGET = {"one_rewind": "X", "two_rewind": "XY", "all_rewind": "XYZ"}


def inputs():
    with ExitStack() as ctx:
        dbs = {
            n: ctx.enter_context(
                closing(
                    sqlite3.connect(
                        (PRIOR / (n + ".sqlite")).resolve().as_uri() + "?mode=ro",
                        uri=True,
                    )
                )
            )
            for n in "XYZ"
        }
        for r in csv.DictReader(ctx.enter_context((PRIOR / "recover.csv").open())):
            if r["kind"] not in TARGET or r["outcome"] != "ack":
                continue
            k = r["key"]
            votes = {
                n: db.execute(
                    "SELECT height,parent,root,roster FROM history WHERE k=? AND height=1 ORDER BY rowid",
                    (k,),
                ).fetchall()
                for n, db in dbs.items()
            }
            old, new = votes["X"]
            q = int(r["threshold"])
            require(old[:2] == new[:2] and old != new)
            senders = [
                "".join(n for n in votes if entry in votes[n]) for entry in (old, new)
            ]
            require(all(len(nodes) >= q for nodes in senders))
            yield (k, old[1], q), old, new, *senders, TARGET[r["kind"]]


def replay(folder, phase):
    with (folder / (phase + ".csv")).open("x", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            ["key", "q", "mode", "reset", "root", "targets", "votes", "certificate"]
        )
        for mode in MODES:
            p = folder / mode
            if phase == "stage":
                init(p)
                if mode in ("full_restore", "missing_history"):
                    init(p / "before")
            for case, old, new, first, second, reset in inputs():
                key, _, q = case
                entry, targets = (old, first) if phase == "stage" else (new, second)
                votes = ""
                for n in targets:
                    path = p
                    if phase == "recover" and n in reset:
                        if mode == "rewind_tip":
                            with closing(connect(p, n)) as db, db:
                                db.execute(
                                    "UPDATE tips SET n=0,link='' WHERE k=?", (key,)
                                )
                        if mode in ("missing_history", "full_restore"):
                            path = p / "before"
                        if mode == "missing_history":
                            with (
                                closing(connect(p, n)) as source,
                                closing(connect(path, n)) as dest,
                                dest,
                            ):
                                tip = source.execute(
                                    "SELECT * FROM tips WHERE k=?", (key,)
                                ).fetchone()
                                require(tip is not None)
                                dest.execute("INSERT INTO tips VALUES (?,?,?)", tip)
                    try:
                        if vote(path, n, case, entry):
                            votes += n
                    except ValueError as e:
                        require(
                            mode in ("rewind_tip", "missing_history")
                            and str(e) == "incomplete journal"
                        )
                out.writerow(
                    [
                        key,
                        q,
                        mode,
                        reset,
                        entry[2],
                        targets,
                        votes,
                        int(len(votes) >= q),
                    ]
                )


def forks(folder):
    p = folder / "forks"
    init(p)
    with (folder / "forks.csv").open("x", newline="") as f:
        out = csv.writer(f)
        out.writerow(["q", "split", "winner", "next", "replacement", "retired_vote"])
        for q, split in product((2, 3), map("".join, product("AB", repeat=3))):
            case = (str(q) + split, "genesis", q)

            def proposal(label):
                return (1, "genesis", digest([case, label]), "XYZ")

            for n, label in zip("XYZ", split, strict=True):
                require(vote(p, n, case, proposal(label)))
            winners = [
                label
                for label in "AB"
                if certify(p, case, proposal(label), "XYZ", "XYZ")
            ]
            require(len(winners) <= 1)
            if not winners:
                out.writerow([q, split, "held", 0, 0, 0])
                continue
            winner = winners[0]
            for n, label in zip("XYZ", split, strict=True):
                with closing(connect(p, n)) as db:
                    require(state(db, n, *case)[5][1] == proposal(label))
            parent = proposal(winner)[2]
            transition = (2, parent, digest([parent, "replace"]), "TYZ")
            require(not vote(p, "T", case, transition))
            require(all(vote(p, n, case, transition) for n in "XYZ"))
            require(not certify(p, case, transition, "XY", "T"))
            require(certify(p, case, proposal(winner), "XYZ", "T"))
            require(not certify(p, case, transition, "XY", "T"))
            require(certify(p, case, transition, "XYZ", "XYZT"))
            child = (3, transition[2], digest([case, "next"]), "TYZ")
            retired = vote(p, "X", case, child)
            require(all(vote(p, n, case, child) for n in "TYZ"))
            advanced = certify(p, case, child, "TYZ", "TYZ")
            out.writerow([q, split, winner, int(advanced), 1, int(retired)])


if __name__ == "__main__":
    folder = Path(sys.argv[2])
    require(sys.argv[1] in ("stage", "recover"))
    replay(folder, sys.argv[1])
    if sys.argv[1] == "recover":
        forks(folder)
