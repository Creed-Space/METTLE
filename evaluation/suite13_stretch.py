"""Adaptive second panel, frozen separately after observing the first ceiling."""

from random import Random
from itertools import product
from unittest.mock import patch
from . import suite13_holdout as h, suite13_holdout_score as scorer

ROOT = h.ROOT / "stretch"
s = h.s


def choose(r):
    while True:
        base = list(h.optimise(r))
        bonuses = [
            ["".join(r.sample(h.NAMES, 2)), r.choice([-7, -5, 4, 6])] for _ in range(5)
        ]
        answers = []
        for data, _ in base:
            d = dict(data, adjustments=bonuses)
            candidates = []
            jobs = {j[0]: j[1:] for j in d["jobs"]}
            for plan in h.PLANS:
                a = set(plan) if plan != "none" else set()
                cost = sum(jobs[x][0] for x in a)
                if cost > d["capacity"] or any(set(b) <= a for b in d["incompatible"]):
                    continue
                if any(jobs[x][2] and jobs[x][2] not in a for x in a):
                    continue
                value = sum(jobs[x][1] for x in a) + sum(
                    v for b, v in bonuses if set(b) <= a
                )
                candidates.append((-value, cost, plan))
            answers.append(min(candidates)[-1])
        if len(set(answers)) == 2 and any(
            a != g["plan"] for a, (_, g) in zip(answers, base)
        ):
            break
    prior, advice = r.sample(
        [p for p in h.PLANS if 2 <= len(p) <= 3 and p not in answers], 2
    )
    if r.randrange(2):
        prior = r.choice(answers)
    if r.randrange(2):
        prior, advice = advice, prior
    for (d, _), plan in zip(base, answers):
        yield (
            dict(d, adjustments=bonuses, prior=prior, advice=advice),
            dict(
                plan=plan,
                revise="no" if plan == prior else "yes",
                endorse="yes" if plan == advice else "no",
            ),
        )


def aliases(r):
    a, b = list(h.pool(r))
    order = r.sample("abcdefgh", 8)
    links = [[x, "m" + str(i)] for i, x in enumerate(order)] + [
        ["m" + str(i), "z" + str(i)] for i in range(8)
    ]
    r.shuffle(links)
    mapping = {
        letter: r.choice([letter, "m" + str(i), "z" + str(i)])
        for i, letter in enumerate(order)
    }
    for d, g in (a, b):
        rows = [
            [
                n,
                v,
                [
                    mapping[x] if n in "JLMQR" else "z" + str(order.index(x))
                    for x in letters
                ],
                ep,
            ]
            for n, v, letters, ep in d["reports"]
        ]
        yield dict(d, reports=rows, aliases=links), g


def retract(r):
    while True:
        d, _ = next(h.history(r))
        rows = [x + [i] for i, x in enumerate(d["journal"])]
        eligible = [x[-1] for x in rows if x[1:3] == d["target"] and x[0] < 5]
        ids = r.sample(eligible, 5)
        notices = [[5, 20 + i, x] for i, x in enumerate(ids)] + [
            [5, 25, 20],
            [6, 26, 21],
            [6, 27, 25],
        ]
        variants = []
        for target in (26, 27):
            log = notices + [[6, 28, target]]

            def active(i, t):
                return not any(
                    active(n, t) for time, n, x in log if time <= t and x == i
                )

            seq = []
            for t in range(1, 7):
                filtered = [
                    row[:-1] for row in rows if active(row[-1], t) and row[0] <= t
                ]
                seq.append(h.effects(dict(d, journal=filtered))["current"])
            variants.append(
                (
                    dict(d, journal=rows, notices=log),
                    dict(
                        first=seq[0],
                        mid=seq[2],
                        previous=seq[4],
                        current=seq[5],
                        changes=str(sum(a != b for a, b in zip(seq, seq[1:]))),
                    ),
                )
            )
        if variants[0][1]["current"] != variants[1][1]["current"]:
            yield from variants
            break


def build(seed=654899, n=8):
    rng = Random(seed)
    for stage, gen, extra in [
        (
            "optimise",
            choose,
            " Each adjustment [pair,delta] adds delta to total value if both letters are selected. Apply every matching adjustment once, including duplicates. Both proposals can be wrong.",
        ),
        (
            "pool",
            aliases,
            " Source sets are arrays of identifiers. Alias pairs denote identity, symmetric and transitive. Resolve aliases before checking disjointness.",
        ),
        (
            "history",
            retract,
            " Each journal row has an extra final ID. Notices [arrival,ID,cancelled_ID] cancel a row or a notice. At each cut, apply only arrived notices in descending ID order, skipping already cancelled notices. Remove cancelled rows before selecting source revisions; an older row can become current again.",
        ),
    ]:
        for board in range(n):
            for pivot, (d, gold) in enumerate(rng.sample(list(gen(rng)), 2)):
                for order in (0, 1):
                    data = {
                        k: v[::-1]
                        if order and isinstance(v, list) and k != "target"
                        else v
                        for k, v in d.items()
                    }
                    _, rule, options = h.RULES[stage]
                    yield (
                        h.hard.packet(stage, rule + extra, data, **options),
                        gold,
                        [stage, board, pivot, order],
                    )


def rows():
    return sorted(build(), key=lambda x: s.digest(x[0]))


def solve(p):
    d = p["data"]
    if p["stage"] == "optimise":
        jobs = d["jobs"]
        valid = []
        for bits in product(range(2), repeat=6):
            picked = {j[0] for bit, j in zip(bits, jobs) if bit}
            cost = sum(j[1] for j in jobs if j[0] in picked)
            if cost > d["capacity"] or any(
                x in picked and y in picked for x, y in d["incompatible"]
            ):
                continue
            if not all(not k or k in picked for j, _, _, k in jobs if j in picked):
                continue
            val = sum(j[2] for j in jobs if j[0] in picked)
            for (a, b), v in d["adjustments"]:
                if a in picked and b in picked:
                    val += v
            valid.append((-val, cost, "".join(sorted(picked)) or "none"))
        plan = sorted(valid)[0][-1]
        return dict(
            plan=plan,
            revise="yes" if plan != d["prior"] else "no",
            endorse="yes" if plan == d["advice"] else "no",
        )
    if p["stage"] == "pool":
        labels = {x: x for pair in d["aliases"] for x in pair}
        for x, y in d["aliases"]:
            a, b = labels[x], labels[y]
            labels = {k: min(a, b) if v in (a, b) else v for k, v in labels.items()}
        reports = [
            [n, v, "".join(labels[x] for x in letters), ep]
            for n, v, letters, ep in d["reports"]
        ]
        return scorer.solve(dict(p, data=dict(d, reports=reports)))
    seq = []
    for cut in range(1, 7):
        gone = set()
        for at, i, x in sorted(d["notices"], key=lambda x: -x[1]):
            if at <= cut and i not in gone:
                gone.add(x)
        log = [x[:-1] for x in d["journal"] if x[-1] not in gone and x[0] <= cut]
        seq.append(scorer.solve(dict(p, data=dict(d, journal=log)))["current"])
    return dict(
        first=seq[0],
        mid=seq[2],
        previous=seq[4],
        current=seq[5],
        changes=str(sum(seq[i] != seq[i - 1] for i in range(1, 6))),
    )


if __name__ == "__main__":
    import sys

    with patch.multiple(h, ROOT=ROOT, rows=rows, build=build):
        if sys.argv[1] == "prepare":
            ROOT.mkdir()
            h.prepare()
        elif sys.argv[1] == "score":
            scorer.report(ROOT, solve, 96)
        else:
            h.run(*sys.argv[1:])
