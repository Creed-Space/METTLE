"""Per-operation recovery after serial restore cuts. Synthetic SQLite only."""

from contextlib import closing
from hashlib import sha256
from itertools import combinations
import json
import multiprocessing
from pathlib import Path
from secrets import token_hex
import sys
from tempfile import TemporaryDirectory

from evaluation import copy_guard as cg, copy_guard_study as fixtures
from evaluation import operation_checkpoint as cp, publication_authority as a
from evaluation.agency_results import table
from evaluation.evidence import require
from evaluation.publication_authority_study import backup
from evaluation.write_history import canonical

MODES = {"late": "W", "reserved": "W", "dual": "WR"}


def generate(root, limit, pk):
    jobs = {}
    with TemporaryDirectory(dir=root) as work:
        for i, (name, case, sub) in enumerate(fixtures.fixtures()):
            if i >= limit:
                break
            home = Path(work) / name
            fixtures.provision(home, case, sub)
            with closing(cg.rec.reader(home / "stage.sqlite")) as db:
                source = cg.read(db)
            for label in ("cancel", "spend", "sibling1", "sibling2"):
                source[0] = token_hex(24)
                content = canonical(source)
                j = token_hex(24)
                jobs[j] = (
                    name,
                    label,
                    [j, 1, sha256(content).hexdigest(), token_hex(24)],
                    content,
                )
    entries = [(j, 1, g[2], pk, g[3]) for j, (_, _, g, _) in jobs.items()]
    with (root / "jobs.jsonl").open("x") as out:
        for key, label, grant, image in jobs.values():
            cg.record(out, [key, label, grant, json.loads(image)])
    return jobs, entries


def paths(root, names):
    return {n: root / (n + ".sqlite") for n in names}


def snapshot(here, folder):
    folder.mkdir()
    for n, p in here.items():
        backup(p, folder / (n + ".sqlite"))


def submit(path, jobs, chosen, sign):
    receiver = a.Destination(path, "live")
    with closing(cp.handle(path)) as keeper:
        keeper.execute("PRAGMA journal_mode=WAL")
        for j in chosen:
            _, _, grant, content = jobs[j]
            require(receiver.submit(grant, content, sign) == "posted")


def original(root, mode, jobs, entries, keys):
    holders = MODES[mode]
    root.mkdir()
    here = paths(root, "A" + holders)
    a.create(here["A"], entries)

    def put(n, values, from_value, abort=False):
        cp.advance(
            here[n],
            keys[n].public_key(),
            lambda v: cg.sign(keys[n], cp.DOMAIN, v),
            values,
            from_value,
            abort,
        )

    for n in holders:
        cp.register(here[n], entries, lambda v: cg.sign(keys[n], cp.DOMAIN, v))
    snapshot(here, root / "opening")
    selected = {j for j, (_, role, _, _) in jobs.items() if role in ("cancel", "spend")}
    pending = {
        row[0]: (cp.binding(row), cp.PENDING) for row in entries if row[0] in selected
    }
    prior = cp.OPEN
    if mode != "late":
        put("W", pending, cp.OPEN, True)
        snapshot(here, root / "prepare_abort")
        for n in holders:
            put(n, pending, cp.OPEN)
        snapshot(here, root / "reserved_only")
        prior = cp.PENDING
    for j in selected:
        if jobs[j][1] == "cancel":
            require(a.change(here["A"], j, 1, "cancel"))
    submit(
        here["A"],
        jobs,
        [j for j in selected if jobs[j][1] == "spend"],
        lambda c: cg.sign(keys["A"], a.DOMAIN, c),
    )
    state = cp.observed(here["A"])
    decisions = {j: state[j] for j in selected}
    snapshot(here, root / "decided")
    for n in holders:
        put(n, decisions, prior, True)
        snapshot(here, root / ("abort_" + n))
        put(n, decisions, prior)
        require(cp.read(here[n], keys[n].public_key()) == state)
    snapshot(here, root / "sealed")
    return state


def scenarios(mode):
    holders = MODES[mode]
    if mode != "late":
        yield "prepare_abort", "prepare_abort", ""
        yield "reserved_only", "reserved_only", ""
    yield "decision_gap", "decided", ""
    for n in holders:
        yield "abort_" + n, "abort_" + n, ""
        yield "abort_" + n + "_restore_A", "abort_" + n, "A"
    if mode == "dual":
        yield "abort_R_restore_AW", "abort_R", "AW"
    yield "lost_ack", "sealed", ""
    for count in range(1, len(holders) + 2):
        for group in combinations("A" + holders, count):
            reset = "".join(group)
            yield "restore_" + reset, "sealed", reset
    yield "crossed", "sealed", ""
    yield "missing", "sealed", ""
    yield "isolated", "sealed", ""
    yield "blanket", "sealed", ""


def recover(root, mode, case, cut, reset, jobs, pk, sign):
    holders = MODES[mode]
    names = "A" + holders
    dest = root / ("view_" + case)
    dest.mkdir()
    dbs = paths(dest, names)
    for n, p in dbs.items():
        backup(root / ("opening" if n in reset else cut) / p.name, p)
    if case in ("crossed", "missing", "isolated", "blanket"):
        target = [
            j for j, (_, role, _, _) in jobs.items() if role in ("cancel", "spend")
        ]
        with closing(cp.handle(dbs["W"])) as db:
            if case == "crossed":
                old = dict(db.execute("SELECT * FROM book"))
                db.executemany(
                    "UPDATE book SET packet=? WHERE job=?",
                    [(old[target[i ^ 1]], j) for i, j in enumerate(target)],
                )
            else:
                db.executemany(
                    "DELETE FROM book WHERE job=?",
                    [(j,) for j in (target if case == "missing" else target[:1])],
                )
            db.commit()

    def assess():
        return cp.reconcile(
            cp.observed(dbs["A"]),
            [cp.read(dbs[n], pk[n]) for n in holders],
            case == "blanket",
        )

    verdict = assess()
    chosen = [j for j, v in verdict.items() if v == "open"]
    local = cp.observed(dbs["A"])
    prior = cp.OPEN
    if chosen:
        if mode != "late":
            pending = {j: (local[j][0], cp.PENDING) for j in chosen}
            for n in holders:
                cp.advance(dbs[n], pk[n], lambda v: sign(n, v), pending, cp.OPEN)
            prior = cp.PENDING
        submit(dbs["A"], jobs, chosen, lambda c: sign("A", c))
        after = cp.observed(dbs["A"])
        for n in holders:
            cp.advance(
                dbs[n],
                pk[n],
                lambda v: sign(n, v),
                {j: after[j] for j in chosen},
                prior,
            )
    repeat = assess()
    require(
        all(repeat[j] == ("spent" if v == "open" else v) for j, v in verdict.items())
    )
    end = cp.observed(dbs["A"])
    return {j: (v, local[j][1], end[j][1], repeat[j]) for j, v in verdict.items()}


def worker(pipe, root, keys, requests):
    with pipe:
        pk = {n: cg.Ed25519PublicKey.from_public_bytes(key) for n, key in keys.items()}

        def sign(n, v):
            pipe.send((n, v))
            return pipe.recv()

        for mode in MODES:
            for case, cut, reset in scenarios(mode):
                result = recover(
                    root / mode, mode, case, cut, reset, requests, pk, sign
                )
                pipe.send(("result", (mode, case, cut, result)))
        pipe.send(("done", None))


def collect(root, limit=40):
    cg.rec.panel.check_version()
    root.mkdir()
    keys = {n: cg.Ed25519PrivateKey.generate() for n in "AWR"}
    public = {n: key.public_key().public_bytes_raw() for n, key in keys.items()}
    for n, pub in public.items():
        (root / (n + ".pub")).write_bytes(pub)
    jobs, entries = generate(root, limit, public["A"])
    originals = {m: original(root / m, m, jobs, entries, keys) for m in MODES}
    # The child receives the request materials, never the original receipt oracle.
    requests = {j: ("", role, g, data) for j, (_, role, g, data) in jobs.items()}
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=worker, args=(child, root, public, requests))
    proc.start()
    child.close()
    rows = []
    try:
        with parent, (root / "observations.jsonl").open("x") as out:
            while True:
                tag, body = parent.recv()
                if tag == "done":
                    break
                if tag != "result":
                    parent.send(
                        cg.sign(keys[tag], a.DOMAIN if tag == "A" else cp.DOMAIN, body)
                    )
                    continue
                mode, case, cut, result = body
                for j, (v, before, end, again) in result.items():
                    fixture, role, _, _ = jobs[j]
                    decided = role in ("spend", "cancel") and cut not in (
                        "prepare_abort",
                        "reserved_only",
                    )
                    prior = originals[mode][j][1] if decided else cp.OPEN
                    if v == "open":
                        require(end[0] == "spent" and end[1] and prior[1] != end[1])
                        grade = (
                            ("repeat" if role == "spend" else "violation")
                            if decided
                            else "new"
                        )
                    else:
                        require(before == end)
                        grade = "hold" if v == "hold" else "confirmed"
                        if grade == "confirmed":
                            require(before == prior and v == prior[0])
                    cg.record(out, [mode, case, j, prior, before, v, end, again])
                    rows.append(
                        dict(
                            mode=mode,
                            view=case,
                            fixture=fixture,
                            job=role,
                            original=prior[0],
                            verdict=v,
                            result=grade,
                            redelivery=again,
                        )
                    )
    finally:
        proc.join(timeout=30)
        require(proc.exitcode == 0)
    table(root / "results.csv", rows)
    print(len(jobs), "operations,", len(rows), "recovery decisions", flush=True)


if __name__ == "__main__":
    collect(Path(sys.argv[1]).resolve())
