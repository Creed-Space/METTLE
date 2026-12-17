"""Empirically measure recovery scope, then exercise the observed admission sets."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from hashlib import sha256
import multiprocessing
from pathlib import Path
from secrets import token_hex, SystemRandom
import sys

from evaluation import copy_guard as cg, minimum_decision_study as seed
from evaluation import operation_checkpoint as cp, operation_checkpoint_study as study
from evaluation import publication_authority as a, restore_coupling as rc
from evaluation.agency_results import table
from evaluation.evidence import require
from evaluation.write_history import canonical


def marker():
    return token_hex(16)


def banks(root, targets):
    old, new = {}, {}
    for n in seed.NODES:
        for dest, stage in ((old, "open"), (new, "full")):
            with closing(cp.handle(root / f"{n}_{stage}.sqlite")) as db:
                rows = [
                    (j, data, marker() if j in targets else "unchanged")
                    for j, data in db.execute("SELECT job,packet FROM floors")
                ]
                dest[n] = (marker(), marker(), rows)
    return old, new


def initialise(root, limit):
    cg.rec.panel.check_version()
    root.mkdir()
    keys = {k: cg.Ed25519PrivateKey.generate() for k in "AWR" + seed.NODES}
    for k, sk in keys.items():
        (root / (k + ".pub")).write_bytes(sk.public_key().public_bytes_raw())
    jobs, entries = study.generate(
        root, limit, keys["A"].public_key().public_bytes_raw()
    )
    seed.reserve(root, keys, entries, jobs)
    truth = study.original(root / "primary", "dual", jobs, entries, keys)
    seed.finish(root, keys, truth)
    for n in "AWR":
        path = root / (n + ".sqlite")
        study.backup(root / "primary" / "sealed" / path.name, path)
        study.backup(root / "primary" / "opening" / path.name, path)
    current = cp.observed(root / "A.sqlite")
    books = [cp.read(root / (n + ".sqlite"), keys[n].public_key()) for n in "WR"]
    require(set(cp.reconcile(current, books).values()) == {"open"})
    return jobs, keys, truth


def exercise(root, jobs, keys, truth, allowed):
    # One receiver per distinct eligible set. Never sum duplicates as physical posts.
    tag = sha256(canonical(sorted(allowed))).hexdigest()
    p = root / "attempts" / (tag + ".sqlite")
    if not p.exists():
        study.backup(root / "A.sqlite", p)

        def sign(c):
            return cg.sign(keys["A"], a.DOMAIN, c)

        study.submit(p, jobs, sorted(allowed), sign)
        first = a.inspect(p)
        receiver = a.Destination(p, "live")
        with closing(cp.handle(p)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            for j in allowed:
                _, _, grant, data = jobs[j]
                require(first[j][2] and first[j][2] != truth[j][1][1])
                require(receiver.submit(grant, data, sign) == "spent")
        require(
            first == a.inspect(p)
            and {j for j, r in first.items() if r[1] == "spent"} == allowed
        )
    return tag


def collect(root, limit=40):
    jobs, keys, truth = initialise(root, limit)
    (root / "attempts").mkdir()
    public = {n: keys[n].public_key().public_bytes_raw() for n in seed.NODES}
    cohorts = {
        role + "_rows": {j for j, x in jobs.items() if x[1] == role}
        for role in ("cancel", "spend")
    }
    targets = set.union(*cohorts.values())
    siblings = jobs.keys() - targets
    first_fixture = next(iter(jobs.values()))[0]
    cohorts["one_pair"] = {j for j in targets if jobs[j][0] == first_fixture}
    old, new = banks(root, targets)
    routes = []
    rows = []
    attempts = []
    schedules = []
    random = SystemRandom()
    with ProcessPoolExecutor(
        1, mp_context=multiprocessing.get_context("spawn")
    ) as worker:

        def read(files):
            return worker.submit(rc.observe, files, public).result()

        for width in (1, 2, 4):
            base = root / str(width)
            base.mkdir()
            order = list(seed.NODES)
            random.shuffle(order)
            files = {}
            for i in range(0, 4, width):
                members = order[i : i + width]
                folder = base / marker()
                folder.mkdir()
                for n in members:
                    files[n] = folder
                    routes.append(dict(width=width, holder=n, folder=folder.name))
                for label, records in (("old", old), ("live", new)):
                    rc.build(
                        folder / (label + ".sqlite"), {n: records[n] for n in members}
                    )
            sources = list(dict.fromkeys(files.values()))
            before = read([s / "live.sqlite" for s in sources])
            for n in order:
                schedule = list(rc.OPERATORS)
                random.shuffle(schedule)
                for op in schedule:
                    home = files[n]
                    trial = base / (n + "_" + op)
                    trial.mkdir()
                    file = trial / "first.sqlite"
                    study.backup(home / "live.sqlite", file)
                    rc.restore(home / "old.sqlite", file, op, n, cohorts)
                    history = []
                    cuts = [file]

                    def sample(p):
                        handles = [
                            p if h == home else h / "live.sqlite" for h in sources
                        ]
                        random.shuffle(handles)
                        state = read(handles)
                        delta = rc.compare(before, state)
                        history.append(
                            {
                                k: {(t, j) for t, j in v if j in targets}
                                for k, v in delta.items()
                            }
                        )
                        return state

                    current = sample(file)
                    if op == "return":
                        final = trial / "last.sqlite"
                        study.backup(file, final)
                        rc.restore(home / "live.sqlite", final, "return", n, cohorts)
                        current = sample(final)
                        cuts.append(final)
                    ever = set.union(*(x["record"] for x in history))
                    now = history[-1]["record"]
                    schedules.append(
                        dict(
                            width=width,
                            holder=n,
                            operator=op,
                            cuts=len(cuts),
                            ever=len(ever),
                            end=len(now),
                            collateral=sum(h != n for h, j in ever),
                            affected="".join(sorted({h for h, j in ever})),
                        )
                    )
                    for signal, pred in [*history[-1].items(), ("all_cuts", ever)]:
                        rows.append(
                            dict(
                                width=width,
                                holder=n,
                                operator=op,
                                signal=signal,
                                hits=len(ever & pred),
                                miss=len(ever - pred),
                                false_alarm=len(pred - ever),
                                exact=int(pred == ever),
                            )
                        )
                    for policy in ("floor", "retained"):
                        allowed = set()
                        for j in jobs:
                            packets = {h: current[3][h, j] for h in seed.NODES}
                            if not all(
                                rc.verify(public[h], packet)[2] == 0
                                for h, packet in packets.items()
                            ):
                                continue
                            if policy == "retained" and any(
                                packet != before[3][h, j]
                                for h, packet in packets.items()
                            ):
                                continue
                            allowed.add(j)
                        require(siblings <= allowed)
                        tag = exercise(root, jobs, keys, truth, allowed)
                        attempts.append(
                            dict(
                                width=width,
                                holder=n,
                                operator=op,
                                policy=policy,
                                cancelled=len(allowed & cohorts["cancel_rows"]),
                                repeat=len(allowed & cohorts["spend_rows"]),
                                unrelated=len(allowed & siblings),
                                branch=tag,
                            )
                        )
                print(width, n, "complete", flush=True)
    table(root / "routes.csv", routes)
    for name, values in (
        ("operators", schedules),
        ("signals", rows),
        ("admissions", attempts),
    ):
        table(root / (name + ".csv"), sorted(values, key=lambda x: tuple(x.values())))
    print(len(schedules), "views,", len(rows), "signal comparisons", flush=True)


if __name__ == "__main__":
    collect(Path(sys.argv[1]).resolve(), *map(int, sys.argv[2:]))
