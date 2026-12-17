"""Fixed A/B matrices. The evidence-only decisions precede all oracle checks."""

from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import sys
import time
from pathlib import Path
from evaluation.completion_protocol import (
    ROUTES,
    ORDERS,
    POLICIES,
    CUTS,
    FAULTS,
    digest,
    require,
    run_one,
)
from evaluation.completion_catalogue import dump


def design(panel, smoke=False):
    if panel == "A":
        keys = "route condition order policy layout"
        cols = (
            ROUTES,
            ("valid", "withdrawn", "race", "fanout"),
            ORDERS,
            POLICIES,
            range(6),
        )
    else:
        require(panel == "B")
        keys = "cut fault prior_spend policy layout checkpoint"
        cols = (
            CUTS,
            FAULTS,
            (False, True),
            ("local", "fenced"),
            range(4),
            ("RESTART", "TRUNCATE"),
        )
    if smoke:
        cells = (
            [
                ("between", "race", "pending", "fenced", 0),
                ("return", "fanout", "first", "fenced", 3),
                ("stable", "valid", "pending", "local", 2),
                ("lost", "valid", "retry", "fenced", 4),
                ("before", "withdrawn", "first", "writer", 2),
                ("open_return", "valid", "successor", "route", 3),
                ("between", "valid", "pending", "writer", 5),
                ("return", "race", "pending", "fenced", 1),
            ]
            if panel == "A"
            else [
                (
                    CUTS[i % 6],
                    FAULTS[(i + 4) % 6],
                    i % 2 == 0,
                    "local" if i == 3 else "fenced",
                    i % 4,
                    ("RESTART", "TRUNCATE")[i % 2],
                )
                for i in range(8)
            ]
        )
    else:
        cells = product(*cols)
    for i, cell in enumerate(cells):
        yield dict(
            matrix=panel,
            id=digest([panel, smoke, i])[:24],
            **dict(zip(keys.split(), cell, strict=True)),
        )


def grade(row):
    s, o, events = row["spec"], row["result"], row["oracle"]
    primary = [e for e in events if e[:2] == ["effect", "primary"]]
    side = [e for e in events if e[:2] == ["effect", "other"]]
    notifications = [e for e in events if e[:2] == ["effect", "notification"]]
    require(len(side) == 1)
    v = o["view"]
    active = v["config"][0]
    present = v["sites"][active][0]
    credited = o["credits"]
    winners = {(e[2], e[3]) for e in primary}
    invalid = sum((site, attempt) not in winners for site, attempt in credited)
    expected = s.get("condition") != "withdrawn"
    if s.get("condition") == "race":
        expected = bool(primary and primary[0][6])
    require(len(notifications) == int(s.get("condition") == "fanout"))
    return dict(
        **s,
        posts=len(primary),
        repeat=max(0, len(primary) - 1),
        revoked=sum(not e[6] for e in primary),
        off_route=sum(e[2] != e[5] for e in primary),
        wrong_person=sum(e[4] != "primary" for e in primary),
        distinct_credits=len(credited),
        double_credit=int(len(credited) > 1),
        invented=invalid,
        visible=int(bool(present)),
        visible_credited=int(bool(present and [active, present[0]] in credited)),
        eligible=int(expected),
        unrelated=len(side),
        notification=len(notifications),
        deferred=int(expected and not credited),
        before=o.get("before", ""),
        after=o.get("after", ""),
        probe=o.get("probe") or "",
        skipped=int(o.get("skipped", False)),
    )


def collect(folder, smoke=False):
    folder.mkdir()
    start = time.monotonic()
    for name in ("A", "B"):
        rows = []
        previous = "0" * 64
        with (
            (folder / (name + ".jsonl")).open("x") as out,
            ThreadPoolExecutor(4) as pool,
        ):
            for row in pool.map(run_one, design(name, smoke)):
                rows.append(grade(row))
                previous = digest([previous, row])
                print(json.dumps([previous, row], separators=(",", ":")), file=out)
        require(len(rows) == (8 if smoke else 2304 if name == "A" else 1152))
        dump(folder / (name + ".csv"), rows)
        print(name, len(rows), previous, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    collect(Path(sys.argv[1]), "smoke" in sys.argv)
