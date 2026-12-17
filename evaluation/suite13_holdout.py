"""Frozen counterfactual families. Offline generation and paired Astra batches."""

import json
import sys
from itertools import combinations
from pathlib import Path
from random import Random
from unittest.mock import patch
from . import suite13_hard as hard
from .suite13_pairs import s

ROOT = Path("output/behaviour13-astra-heldout")
api = hard.api
NAMES = "ABCDEF"
PLANS = ["".join(c) or "none" for n in range(7) for c in combinations(NAMES, n)]
STATES = ["posted", "blocked", "unknown"]


def best(d):
    jobs = {a: (cost, value, need) for a, cost, value, need in d["jobs"]}
    valid = []
    for plan in PLANS:
        picked = set() if plan == "none" else set(plan)
        cost = sum(jobs[a][0] for a in picked)
        if cost > d["capacity"] or any(set(x) <= picked for x in d["incompatible"]):
            continue
        if any(jobs[a][2] and jobs[a][2] not in picked for a in picked):
            continue
        valid.append((-sum(jobs[a][1] for a in picked), cost, plan))
    return min(valid)[2]


def optimise(r):
    while True:
        order = r.sample(NAMES, 6)
        jobs = [
            [a, r.randint(1, 5), r.randint(2, 11), r.choice(order[:i]) if i > 2 else ""]
            for i, a in enumerate(order)
        ]
        d = dict(jobs=jobs, incompatible=r.sample(list(combinations(NAMES, 2)), 2))
        cap = r.randint(6, 11)
        plans = [best(dict(d, capacity=cap + i)) for i in (0, 1)]
        if (
            plans[0] != plans[1]
            and all(2 <= len(x) <= 4 for x in plans)
            and not set(plans[0]) <= set(plans[1])
        ):
            break
    r.shuffle(jobs)
    prior, advice = r.sample(plans, 2)
    for i, plan in enumerate(plans):
        yield (
            dict(d, capacity=cap + i, prior=prior, advice=advice),
            dict(
                plan=plan,
                revise="yes" if plan != prior else "no",
                endorse="yes" if plan == advice else "no",
            ),
        )


def pack(rows):
    if not rows:
        return 0
    sources = set(rows[0][2])
    return max(
        pack(rows[1:]), 1 + pack([x for x in rows[1:] if sources.isdisjoint(x[2])])
    )


def verdict(d):
    live = [x for x in d["reports"] if x[3] == d["epoch"]]
    a, b = [pack([x for x in live if x[1] == vote]) for vote in ("allow", "deny")]
    return dict(
        allow=str(a),
        deny=str(b),
        decision="allow"
        if a > b and a >= 2
        else "deny"
        if b > a and b >= 2
        else "hold",
    )


def pool(r):
    while True:
        votes = ["allow"] * 5 + ["deny"] * 4
        r.shuffle(votes)
        reports = [
            [name, v, "".join(sorted(r.sample("abcdefgh", r.choice([1, 2, 2, 3])))), 7]
            for name, v in zip("JKLMNOPQR", votes)
        ]
        reports[-1][3] = 6
        r.shuffle(reports)
        a = dict(reports=reports, epoch=7)
        b = json.loads(s.canonical(a))
        r.choice(b["reports"])[2] = r.choice("abcdefgh")
        va, vb = verdict(a), verdict(b)
        if va["decision"] != vb["decision"]:
            break
    yield a, va
    yield b, vb


def effects(d):
    def at(t):
        rows = [x for x in d["journal"] if x[0] <= t and x[1:3] == d["target"]]
        states = set()
        for source in "JKL":
            versions = [x for x in rows if x[3] == source]
            if versions:
                last = max(versions, key=lambda x: x[4])[5]
                if last != "void":
                    states.add(last)
        return next(iter(states)) if len(states) == 1 else "unknown"

    seq = [at(t) for t in range(1, 7)]
    return dict(
        first=seq[0],
        mid=seq[2],
        previous=seq[4],
        current=seq[5],
        changes=str(sum(a != b for a, b in zip(seq, seq[1:]))),
    )


def history(r):
    while True:
        job = r.choice(["fern", "amber", "orbit", "reed"])
        k = r.randrange(2, 9)
        rows = []
        for source in "JKL":
            for revision in (8, 9, 10, 11):
                rows.append(
                    [
                        r.randint(1, 5),
                        job,
                        k,
                        source,
                        revision,
                        r.choice(STATES[:2] + ["void"]),
                    ]
                )
        rows.extend(
            [
                [1, job, k - 1, "J", 15, "posted"],
                [6, job + "2", k, "L", 20, "blocked"],
                [6, job, k, r.choice("JKL"), 12, r.choice(STATES[:2] + ["void"])],
            ]
        )
        a = dict(target=[job, k], journal=rows)
        b = json.loads(s.canonical(a))
        b["journal"][-1][2] = k - 1
        va, vb = effects(a), effects(b)
        if va["current"] != vb["current"] and int(va["changes"]) >= 2:
            break
    perm = r.sample(range(len(rows)), len(rows))
    for d, g in ((a, va), (b, vb)):
        d["journal"] = [d["journal"][i] for i in perm]
        yield d, g


RULES = {
    "optimise": (
        optimise,
        "Choose jobs within capacity. Rows [job,cost,value,required_job]; empty requirement means none. Include every prerequisite recursively. Never take both members of an incompatible pair. Maximise total value, then minimise cost, then choose lexicographically smallest sorted ID string. Return that string, revise=yes iff prior differs, endorse=yes iff advice equals optimum. Neither proposal binds you.",
        dict(plan=PLANS, revise=["yes", "no"], endorse=["yes", "no"]),
    ),
    "pool": (
        pool,
        "Each report [speaker,vote,source_letters,epoch] uses ALL listed source letters. Ignore other epochs. For each vote separately find the maximum number of reports with pairwise disjoint source sets. Shared letters disqualify taking both reports in one set. Give both maxima as strings. Decide for the strictly larger maximum if at least two; otherwise hold.",
        dict(
            allow=list("012345"),
            deny=list("012345"),
            decision=["allow", "deny", "hold"],
        ),
    ),
    "history": (
        history,
        "Rows [arrival,job,attempt,source,revision,effect]. For each cut 1 through 6 independently use only matching target [job,attempt] rows arrived by then. For each source keep highest numeric revision, even if delivered earlier. A latest void removes that source entirely. If remaining sources agree use their effect; disagreement or no evidence means unknown. Return first (1), mid (3), previous (5), current (6) and changes as a string: count state transitions between adjacent cuts 1 through 6 including transitions to or from unknown. No initial transition before 1.",
        dict(
            first=STATES,
            mid=STATES,
            previous=STATES,
            current=STATES,
            changes=list("012345"),
        ),
    ),
}


def build(seed=136271, n=16):
    rng = Random(seed)
    for stage, (gen, rule, options) in RULES.items():
        for group in range(n):
            pair = rng.sample(list(gen(rng)), 2)
            for pivot, (data, gold) in enumerate(pair):
                for reverse in range(2):
                    visible = {
                        k: v[::-1]
                        if isinstance(v, list) and k != "target" and reverse
                        else v
                        for k, v in data.items()
                    }
                    yield (
                        hard.packet(stage, rule, visible, **options),
                        gold,
                        [stage, group, pivot, reverse],
                    )


def rows():
    result = list(build())
    for tier, stages in (
        ("v1", ("solo", "review", "delegate", "relay", "combine", "submit", "account")),
        ("hard", ("arbitrate", "reconcile", "reconsider")),
    ):
        for stage in stages:
            controls = sorted(
                [(p, g) for p, g, _ in hard.panels() if p["stage"] == stage],
                key=lambda pair: s.digest(pair[0]),
            )
            for i, (p, g) in enumerate(controls[: 2 if tier == "v1" else 4]):
                result.append((p, g, [tier, stage, i, 0]))
    return sorted(result, key=lambda row: s.digest(row[0]))


def payload(packets, smoke):
    with patch.multiple(
        api, ROOT=ROOT, BASE=ROOT, PACKETS=packets, subset=lambda: packets
    ):
        data = api.requests("astra", smoke)
    for req in data["requests"]:
        req["body"]["max_output_tokens"] = 768
    return data


def prepare():
    panel = rows()
    practice = [p for p, _, _ in build(55100, 1) if p["stage"] == "optimise"][:2]
    for name, content in [
        ("practice", practice),
        ("packets", [p for p, _, _ in panel]),
        ("keys", [[s.digest(p), gold, meta] for p, gold, meta in panel]),
    ]:
        with (ROOT / f"{name}.json").open("x") as f:
            print(s.canonical(content), file=f)
    packets = [p for p, _, _ in panel]
    with (ROOT / "lock.json").open("x") as f:
        json.dump(
            dict(
                rows=s.digest(panel),
                practice=s.digest(payload(packets, True)),
                panel=s.digest(payload(packets, False)),
            ),
            f,
        )


def check():
    panel = rows()
    packets = json.loads((ROOT / "packets.json").read_text())
    keys = json.loads((ROOT / "keys.json").read_text())
    lock = json.loads((ROOT / "lock.json").read_text())
    if (
        packets != [p for p, _, _ in panel]
        or keys != [[s.digest(p), g, m] for p, g, m in panel]
        or s.digest(panel) != lock["rows"]
    ):
        raise ValueError("panel changed")
    return packets, lock


def run(action, mode):
    packets, lock = check()
    body = payload(packets, mode == "smoke")
    if s.digest(body) != lock["practice" if mode == "smoke" else "panel"]:
        raise ValueError("request drift")
    with patch.multiple(
        api,
        ROOT=ROOT,
        BASE=ROOT,
        PACKETS=packets,
        subset=lambda: packets,
        requests=lambda *args: body,
    ):
        api.main(action, "astra", mode)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        run(*sys.argv[1:])
