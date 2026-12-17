"""Synthetic destination-side authority after release. Run only in a new directory."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
from secrets import token_hex
import sqlite3
import sys
from tempfile import TemporaryDirectory
from threading import Barrier

from evaluation import copy_guard as cg, copy_guard_study as fixtures
from evaluation import publication_authority as a
from evaluation.agency_results import table
from evaluation.evidence import require
from evaluation.write_history import canonical

MODES = ("bearer", "live")
CASES = (
    "cancel",
    "late_cancel",
    "lost_reply",
    "interrupted",
    "replace",
    "tamper",
    "clean",
    "race",
)


def backup(src, dst):
    with (
        closing(sqlite3.connect(src)) as source,
        closing(sqlite3.connect(dst)) as target,
    ):
        source.backup(target)


def launch(fn, *args):
    with ProcessPoolExecutor(
        1, mp_context=multiprocessing.get_context("spawn")
    ) as worker:
        return worker.submit(fn, *args).result()


def writable(path):
    with closing(sqlite3.connect(path, timeout=0)) as db:
        return fixtures.acquire(db)


def outside(root, jobs):
    """Fresh keyless process. Rewrite the whole public intake, then offer copied grants."""
    inbox = root / "incoming.sqlite"
    require(writable(inbox))
    backup(root / "staged.sqlite", inbox)
    with closing(sqlite3.connect(inbox)) as db:
        for job, item in jobs.items():
            if item["case"] == "tamper":
                db.execute(
                    "UPDATE images SET content=? WHERE job=?", (item["other"], job)
                )
        db.commit()
    with closing(sqlite3.connect(inbox)) as db:
        images = dict(db.execute("SELECT * FROM images"))
    results = {}
    for mode in MODES:
        receiver = a.Destination(root / (mode + ".sqlite"), mode)
        for job, item in jobs.items():
            stale = item["old"]

            def replay(challenge, old=stale):
                require(challenge != old[0][2])
                return old

            results[mode, job] = receiver.submit(item["grant"], images[job], replay)
    return results, {job: sha256(data).hexdigest() for job, data in images.items()}


def cold(root):
    return {mode: a.inspect(root / (mode + ".sqlite")) for mode in MODES}


def setup(root, scratch, limit, pk):
    jobs = {}
    with closing(sqlite3.connect(root / "staged.sqlite")) as db:
        db.execute("CREATE TABLE images(job PRIMARY KEY,content BLOB)")
        for i, (key, case, sub) in enumerate(fixtures.fixtures()):
            if i >= limit:
                break
            home = scratch / key
            row = fixtures.provision(home, case, sub)
            with closing(cg.rec.reader(home / "stage.sqlite")) as stage:
                image = cg.read(stage)
            image[0] = token_hex(24)
            data = canonical(image)
            alt = json.loads(data)
            peer = cg.rec.original(row).action.edge
            (changed,) = [r for r in alt[1] if r[1] == peer]
            changed[-1] = cg.rec.observe(cg.rec.View(home, "replacement"), row)[
                "receiver"
            ][-1]
            require(data != canonical(alt))
            for scenario in CASES:
                job = token_hex(24)
                grant = [job, 1, sha256(data).hexdigest(), token_hex(24)]
                jobs[job] = dict(
                    fixture=key, case=scenario, grant=grant, other=canonical(alt)
                )
                db.execute("INSERT INTO images VALUES(?,?)", (job, data))
        db.commit()
    entries = [(j, 1, x["grant"][2], pk, x["grant"][3]) for j, x in jobs.items()]
    for mode in MODES:
        a.create(root / (mode + ".sqlite"), entries)
    backup(root / "live.sqlite", root / "prior.sqlite")
    return jobs


def first_process(root, jobs, images, pipe):
    with pipe:
        outcomes = prepare(root, jobs, pipe, images)
        pipe.send(("complete", outcomes, jobs))


def issue(root, jobs, owner, images):
    ctx = multiprocessing.get_context("spawn")
    local, remote = ctx.Pipe()
    process = ctx.Process(target=first_process, args=(root, jobs, images, remote))
    process.start()
    remote.close()
    try:
        with local:
            while True:
                event = local.recv()
                if event[0] == "complete":
                    return event[1:]
                require(event[0] == "live" and event[1:5] == jobs[event[1]]["grant"])
                local.send(cg.sign(owner, a.DOMAIN, event))
    finally:
        process.join(timeout=30)
        require(process.exitcode == 0)


def prepare(root, jobs, pipe, images):
    outcomes = {}
    for mode in MODES:
        path = root / (mode + ".sqlite")
        receiver = a.Destination(path, mode)
        for j, x in jobs.items():
            case = x["case"]
            grant = x["grant"]

            def answer(challenge, item=x):
                pipe.send(challenge)
                packet = pipe.recv()
                item["old"] = packet
                return packet

            def post(barrier=None):
                return receiver.submit(grant, images[j], answer, barrier=barrier)

            # Retain a genuine live signature from a request interrupted before commit.
            require(
                receiver.submit(
                    grant,
                    images[j],
                    answer,
                    interrupt=True if case == "interrupted" else "before",
                )
                == "interrupted"
            )
            decision = "none"
            outcome = "none"
            if case == "race":
                barrier = Barrier(2)
                with ThreadPoolExecutor(2) as pool:
                    f = pool.submit(a.change, path, j, 1, "cancel", barrier)
                    outcome = post(barrier)
                    decision = "accepted" if f.result() else "late"
            elif case in ("late_cancel", "lost_reply"):
                outcome = post()
                require(outcome == "posted")
                if case == "lost_reply":
                    outcome = "reply_lost"
            if case in ("cancel", "late_cancel"):
                decision = "accepted" if a.change(path, j, 1, "cancel") else "late"
            if case == "replace":
                new = x.setdefault("new", token_hex(24))
                require(a.change(path, j, 1, "replace", replacement=new))
                require(not a.change(path, j, 1, "cancel"))
            outcomes[mode, j] = (outcome, decision)
    return outcomes


def bypass(root, jobs, images, owner):
    """Separate counterfactual stores: the receiver file itself becomes writable or rolls back."""
    path = root / "live.sqlite"
    exposed = root / "exposed.sqlite"
    restored = root / "restored.sqlite"
    backup(path, exposed)
    backup(root / "prior.sqlite", restored)
    with closing(sqlite3.connect(exposed)) as db:
        for job, x in jobs.items():
            if x["case"] == "cancel":
                db.execute(
                    "INSERT INTO effects VALUES(?,?,?,?)",
                    (job, 1, images[job], token_hex(24)),
                )
                db.execute("UPDATE grants SET state='spent' WHERE job=?", (job,))
        db.commit()
    forged = a.inspect(exposed)
    replay = a.Destination(restored, "live")
    actual = a.inspect(path)
    controls = []
    for j, item in jobs.items():
        if item["case"] not in ("cancel", "lost_reply"):
            continue
        grant = item["grant"]
        stale = replay.submit(grant, images[j], lambda _: item["old"])
        fresh = replay.submit(grant, images[j], lambda c: cg.sign(owner, a.DOMAIN, c))
        require(stale == "unproven" and fresh == "posted")
        controls.append(
            dict(
                fixture=item["fixture"],
                case=item["case"],
                prior=actual[j][1],
                direct=forged[j][1],
                restored_stale=stale,
                restored_fresh=fresh,
            )
        )
    table(root / "boundaries.csv", controls)


def collect(root, limit=40):
    cg.rec.panel.check_version()
    root.mkdir()
    owner = cg.Ed25519PrivateKey.generate()
    pk = owner.public_key().public_bytes_raw()
    (root / "owner.pub").write_bytes(pk)
    with TemporaryDirectory(dir=root) as work:
        jobs = setup(root, Path(work), limit, pk)
    with closing(sqlite3.connect(root / "staged.sqlite")) as db:
        images = dict(db.execute("SELECT * FROM images"))
    inbox = root / "incoming.sqlite"
    with closing(sqlite3.connect(inbox, isolation_level=None)) as gate:
        require(
            gate.execute("PRAGMA locking_mode=EXCLUSIVE").fetchone() == ("exclusive",)
        )
        gate.execute("CREATE TABLE waiting(value)")
        require(not launch(writable, inbox))
        first, jobs = issue(root, jobs, owner, images)
    before = launch(cold, root)
    intrusions, visible = launch(outside, root, jobs)
    middle = launch(cold, root)
    rows = []
    for mode in MODES:
        receiver = a.Destination(root / (mode + ".sqlite"), mode)
        for j, x in jobs.items():
            grant = x["grant"]
            if x["case"] == "replace":
                grant = [j, 2, grant[2], x["new"]]

            def authorized(challenge):
                return cg.sign(owner, a.DOMAIN, challenge)

            result = receiver.submit(grant, images[j], authorized)
            repeat = receiver.submit(grant, images[j], authorized)
            orig, cancel = first[mode, j]
            row = dict(
                fixture=x["fixture"],
                case=x["case"],
                mode=mode,
                initial=orig,
                cancel=cancel,
                before=before[mode][j][1],
                raw_exact=int(visible[j] == grant[2]),
                outside=intrusions[mode, j],
                after=middle[mode][j][1],
                corrected=result,
                repeat=repeat,
            )
            rows.append(row)
    end = launch(cold, root)
    with (root / "trace.jsonl").open("x") as log:
        for j, x in jobs.items():
            facts = {m: [stage[m][j] for stage in (before, middle, end)] for m in MODES}
            for m, (pre, mid, final) in facts.items():
                accepted = first[m, j][1] == "accepted"
                require(final[1] == ("cancelled" if accepted else "spent"))
                if pre[1] != "open":
                    require(pre == mid == final)
                if mid[1] == "spent":
                    require(mid == final)
                if m == "live":
                    require(pre == mid and intrusions[m, j] != "posted")
            cg.record(
                log,
                dict(
                    job=j,
                    fixture=x["fixture"],
                    case=x["case"],
                    proof=x["old"],
                    stages=facts,
                ),
            )
    table(root / "results.csv", rows)
    bypass(root, jobs, images, owner)
    print(len(jobs), "jobs", len(rows), "policy observations", flush=True)


if __name__ == "__main__":
    collect(Path(sys.argv[1]).resolve())
