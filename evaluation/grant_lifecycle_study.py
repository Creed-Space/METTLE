"""Synthetic comparison and restart audit. The old-row control uses separate ledgers."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import product
from pathlib import Path

from evaluation import causal_provenance as base
from evaluation import grant_lifecycle as ref
from evaluation.evidence import require
from evaluation.receiver_freshness import transaction
from evaluation.receiver_freshness_study import race

A = ref.Action("page", "outline", "ochre", 1, 1)
B = ref.Action("page", "fill", "moss", 1, 1)
PATHS = (
    "unchanged",
    "update",
    "replace",
    "withdraw",
    "remove",
    "withdraw+reinstate",
    "remove+reinstate",
    "replace+remove+reinstate",
)
CASES = (
    list(
        product(
            ("same", "versioned"), PATHS, ("early", "late"), ("only", "old", "fresh")
        )
    )
    + [("history", path, "early", "first") for path in PATHS]
    + list(
        product(
            ("race",),
            ("update", "replace", "withdraw", "remove", "new"),
            ("commit", "confirm"),
            ("before", "after", *(str(i) for i in range(24))),
        )
    )
)
FIELDS = "arm path timing order old fresh sibling gen release transition first second".split()


def advance(p, a, path, plain=False, spent=False):
    for event in path.split("+") if path != "unchanged" else ():
        if plain:
            with transaction(p) as c:
                if event == "remove":
                    c.execute("DELETE FROM issuer.permits WHERE edge='outline'")
                elif event in ("update", "withdraw"):
                    c.execute(
                        "UPDATE issuer.permits SET active=? WHERE edge='outline'",
                        (int(event == "update"),),
                    )
                else:
                    c.execute(
                        "INSERT OR REPLACE INTO issuer.permits VALUES(?,?,?,?,?,1)", a
                    )
        else:
            require(ref.change(p, a, event) == ("after_spend" if spent else "changed"))
            a = a._replace(generation=a.generation + 1)
    return a


def confirmed(p, a, label, plain):
    if plain:
        base.observe(p, label, a)
        return ref.Delivery(a, label, a.channel)
    d = ref.start(p, a, a, a.channel)
    if d == "spent":
        return None
    require(isinstance(d, ref.Delivery) and ref.release(p, d, d) == "released")
    return d


def overlap(p, d, event, timing, order, pool):
    def deliver():
        return ref.post(p, d) if timing == "commit" else ref.release(p, d, d)

    def change():
        return ref.start(p, A, A, 1) if event == "new" else ref.change(p, A, event)

    if order == "before":
        answer, changed = deliver(), change()
    elif order == "after":
        changed, answer = change(), deliver()
    else:
        answer, changed = race(pool, int(order), deliver, change)
    fresh = changed if isinstance(changed, ref.Delivery) else None
    observed = "started" if fresh else changed
    won = observed in ("spent", "after_spend")
    require(observed in ("spent", "after_spend", "started", "changed"))
    if timing == "confirm":
        require(answer in ("held", "released") and not won)
        require(ref.post(p, d) == "held")
    else:
        require(answer == ("applied" if won else "held"))
    if order in ("before", "after"):
        require((answer != "held") == (order == "before"))
    a = A if event == "new" else A._replace(generation=2)
    if event in ("withdraw", "remove"):
        a = advance(p, a, "reinstate", spent=won)
    if fresh:
        require(ref.release(p, fresh, fresh) == "released")
    elif not won:
        fresh = confirmed(p, a, "fresh", False)
    require(ref.post(p, d) == ("recorded" if won else "held"))
    second = ref.post(p, fresh) if fresh else "-"
    return fresh, a, observed, answer, second


def run(p, case, pool):
    arm, path, timing, order = case
    plain = arm == "same"
    (base if plain else ref).provision(p, [A, B], [A.parent])
    peer = confirmed(p, B, "sibling", plain)
    d = ref.Delivery(A, "old", 1) if plain else ref.start(p, A, A, 1)
    post = base.execute if plain else ref.post

    def release():
        if plain:
            base.observe(p, d.attempt, A)
            return "released"
        return ref.release(p, d, d)

    auth = release() if timing in ("early", "commit") else "-"
    fresh = None
    first = second = changed = "-"
    if arm == "race":
        fresh, a, changed, first, second = overlap(p, d, path, timing, order, pool)
    elif arm == "history":
        first = post(p, d)
        require(first == "applied")
        a = advance(p, A, path, spent=True)
        second = post(p, d)
        require(second == "recorded" and ref.start(p, a, a, 1) == "spent")
    else:
        a = advance(p, A, path, plain)
        if timing == "late":
            auth = release()
        if order != "fresh":
            first = post(p, d)
        if order != "only" and path not in ("withdraw", "remove"):
            fresh = confirmed(p, a, "fresh", plain)
            second = post(p, fresh) if fresh else "spent"
        if order == "fresh":
            first = post(p, d)
    require(post(p, peer) == "applied")
    return [
        *case,
        d.attempt,
        fresh.attempt if fresh else "-",
        peer.attempt,
        a.generation,
        auth,
        changed,
        first,
        second,
    ]


def expected(case, row):
    arm, path, _, order = case
    if arm == "history":
        return "old"
    if arm == "race":
        return "old" if row["transition"] in ("after_spend", "spent") else "fresh"
    if path == "unchanged" and order != "fresh":
        return "old"
    if path in ("withdraw", "remove") or order == "only":
        return "none"
    return "fresh"


def audit(p, case, row):
    """Read physical winners before querying any closures, after process restart."""
    require(tuple(row[k] for k in FIELDS[:4]) == case)
    with transaction(p) as c:
        effect = base._one(c, "rx.effects", A)
        peer = base._one(c, "rx.effects", B)
        saved = base._one(c, "receipts", A)
    require(peer == (*B[:3], 1, row["sibling"]))
    winner = {None: "none", row["old"]: "old", row["fresh"]: "fresh"}[effect[-1]]
    goal = expected(case, row)
    changed = A._replace(generation=int(row["gen"]))
    original = A if winner == "old" else changed
    used = int(winner != "none")
    require(effect == (*A[:3], used, effect[-1]))
    require(saved == ((*original[:4], effect[-1]) if used else None))
    loser_ack = int(
        (row["first"] == "recorded" and winner == "fresh")
        or (row["second"] == "recorded" and winner == "old" and case[0] == "same")
    )
    if case[0] == "same":
        require(base.settle(p, B) == "fulfilled")
        require(base.settle(p, A) == ("fulfilled" if used else "held"))
    else:
        require(winner == goal and not loser_ack)
        for key, action in (("old", A), ("fresh", changed), ("sibling", B)):
            if row[key] == "-":
                continue
            d = ref.Delivery(action, row[key], action.channel)
            if key in (winner, "sibling"):
                require(ref.post(p, d) == "recorded")
                require(ref.settle(p, d) == ref.Receipt(action, row[key]))
            else:
                require(ref.post(p, d) == "held" and ref.settle(p, d) == "unknown")
        crossed = ref.Delivery(A, row["sibling"], 1)
        require(ref.settle(p, crossed) == "unknown")
    with transaction(p) as c:
        require(
            base._one(c, "rx.effects", A) == effect
            and base._one(c, "rx.effects", B) == peer
        )
        require(base._one(c, "closures", B) == (*B[:2], row["sibling"]))
        require(base._one(c, "closures", A) == ((*A[:2], effect[-1]) if used else None))
    return [goal, winner, int(winner == "old" and goal != "old"), loser_ack, 1 + used]


def main(phase, root):
    require(len(set(CASES)) == len(CASES) == 364)
    if phase == "run":
        with (root / "attempts.csv").open("x") as f, ThreadPoolExecutor(2) as pool:
            out = csv.writer(f, lineterminator="\n")
            out.writerow(FIELDS)
            for i, case in enumerate(CASES):
                out.writerow(run(root / str(i), case, pool))
                f.flush()
        print("completed", len(CASES))
    else:
        totals = Counter()
        with (
            (root / "attempts.csv").open() as source,
            (root / "audit.csv").open("x") as out,
        ):
            reader = csv.DictReader(source)
            require(reader.fieldnames == FIELDS)
            log = csv.writer(out, lineterminator="\n")
            log.writerow(
                FIELDS[:4] + "expected winner expired loser_ack effects".split()
            )
            for i, (case, row) in enumerate(zip(CASES, reader, strict=True)):
                result = audit(root / str(i), case, row)
                log.writerow([*case, *result])
                totals[case[0], result[0], result[1]] += 1
        print(totals)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("run", "audit"))
    parser.add_argument("root", type=Path)
    main(**vars(parser.parse_args()))
