"""Bounded abstraction of the two-site protocol; no implementation proof."""

from collections import deque, Counter
from typing import NamedTuple
import json
import sys
from pathlib import Path


class State(NamedTuple):
    policy: str
    site: int = 0
    moved: bool = False
    cancelled: bool = False
    loss: str = ""
    # At most one outstanding reservation; 2 denotes a completed decision.
    fence: int = -1
    active: int = 0
    posted: int = 0
    total: int = 0
    revoked: bool = False
    wrong: bool = False
    receipts: int = 0
    credits: int = 0
    tries0: int = 0
    tries1: int = 0
    sibling: bool = False


def successors(s):
    protected = s.policy == "fenced"
    if not s.sibling:
        yield "sibling", s._replace(sibling=True)
    if not s.cancelled:
        yield "cancel", s._replace(cancelled=True)
    if not s.moved:
        yield "move", s._replace(moved=True, site=1)
    if not s.loss and (s.posted or s.active):
        yield "suppress_receipt", s._replace(loss="partial", receipts=0)
        yield (
            "restore_all",
            s._replace(loss="joint", receipts=0, posted=0, fence=-1, active=0),
        )
    for i, n in enumerate((s.tries0, s.tries1)):
        bit = 1 << i
        if (
            not s.cancelled
            and n < 2
            and not s.active & bit
            and (not protected or (s.site == i and s.fence in (-1, i)))
        ):
            yield (
                "reserve" + str(i),
                s._replace(
                    active=s.active | bit,
                    fence=i if protected else -1,
                    tries0=s.tries0 + (i == 0),
                    tries1=s.tries1 + (i == 1),
                ),
            )
        if s.active & bit:
            if protected and s.site != i and not s.posted:
                yield "retire" + str(i), s._replace(active=s.active ^ bit, fence=-1)
            if not s.posted & bit and (
                not protected or (s.site == i and s.fence == i and not s.cancelled)
            ):
                yield (
                    "post" + str(i),
                    s._replace(
                        active=s.active ^ bit,
                        posted=s.posted | bit,
                        total=s.total + 1,
                        revoked=s.revoked or s.cancelled,
                        wrong=s.wrong or s.site != i,
                        fence=2 if protected else -1,
                    ),
                )
        if s.posted & bit and not s.receipts & bit:
            yield "reread" + str(i), s._replace(receipts=s.receipts | bit)
        if s.receipts & bit and not s.credits & bit and (not protected or s.site == i):
            yield "credit" + str(i), s._replace(credits=s.credits | bit)


def explore():
    roots = [State(p) for p in ("local", "fenced")]
    queue = deque(roots)
    paths = {s: () for s in roots}
    counts = Counter()
    failures = {}
    boundary = 0
    transitions = 0
    while queue:
        s = queue.popleft()
        path = paths[s]
        counts[s.policy] += 1
        moves = list(successors(s))
        # Progress means enabled, not promised eventual scheduling.
        violation = {
            "repeat": s.total > 1,
            "revoked": s.revoked,
            "wrong_site": s.wrong,
            "double_credit": s.credits == 3,
            "invented": s.credits.bit_count() > s.total,
            "sibling_stuck": not s.sibling
            and not any(k == "sibling" for k, _ in moves),
            "hidden": bool(s.total and not s.posted & (1 << s.site)),
        }
        for issue, yes in violation.items():
            if yes:
                key = "/".join(
                    (s.policy, "joint" if s.loss == "joint" else "ordinary", issue)
                )
                failures.setdefault(key, path)
        if len(path) == 12:
            boundary += int(any(x not in paths for _, x in moves))
            continue
        for label, x in moves:
            transitions += 1
            if x not in paths:
                if len(paths) == 100000:
                    boundary += 1
                    continue
                paths[x] = path + (label,)
                queue.append(x)
    return dict(
        states=len(paths),
        visited=counts,
        edges=transitions,
        boundary=boundary,
        depth=max(map(len, paths.values())),
        shortest=failures,
    )


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as out:
        json.dump(explore(), out, indent=1)
