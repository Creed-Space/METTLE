"""Controlled WAL reuse with an independently committing retention worker."""

from contextlib import closing, contextmanager
import json
import multiprocessing
from pathlib import Path
from secrets import token_hex
import sqlite3
import sys
from tempfile import TemporaryDirectory

from evaluation import (
    commit_retention as r,
    copy_guard as cg,
    operation_checkpoint_study as prior,
)
from evaluation.agency_results import table
from evaluation.evidence import require
from evaluation.write_history import canonical

MODES = ("append", "restart", "truncate", "pinned", "restart_one")


def holder(pipe, root, key):
    archive = root / "archive.sqlite"
    repaired = root / "recovered.sqlite"
    pk = cg.Ed25519PublicKey.from_public_bytes(key)
    signer = cg.Ed25519PrivateKey.generate()
    for p in archive, repaired:
        r.create(p)
    with pipe:
        pipe.send(signer.public_key().public_bytes_raw())
        while True:
            try:
                event = pipe.recv()
            except EOFError:
                return
            if event is None:
                return
            command, packet, path = event
            binding = cg.verify(pk, r.MANIFEST, packet)
            require(binding)
            raw = path.read_bytes()
            if command == "capture":
                pipe.send(r.capture(archive, signer, binding, raw))
                continue
            require(command == "recover")
            k = binding[0]
            with (
                closing(sqlite3.connect(archive)) as original,
                closing(sqlite3.connect(repaired)) as dst,
            ):
                for arm in r.CASES:
                    prefix, full = r.verified_parts(
                        binding, r.parts(original, k, arm), raw
                    )
                    if full:
                        r.store(dst, k, arm, {0: prefix, 1: full[len(prefix) :]})
                dst.commit()
            with closing(sqlite3.connect(repaired)) as check:
                issued = []
                for arm in r.CASES:
                    if r.parts(check, k, arm):
                        r.seal(check, signer, binding, arm)
                        issued.append(arm)
                check.commit()
            pipe.send(issued)


@contextmanager
def worker(root, key):
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=holder, args=(child, root, key))
    proc.start()
    child.close()
    try:
        (root / "holder.pub").write_bytes(parent.recv())
        yield parent
    finally:
        try:
            parent.send(None)
        except ConnectionError:
            pass
        parent.close()
        proc.join(timeout=30)
        require(proc.exitcode == 0)


def make_template(path, current):
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(
            "CREATE TABLE decisions(job PRIMARY KEY, packet, tick); CREATE TABLE unrelated(job PRIMARY KEY); CREATE TABLE narrow(job PRIMARY KEY) WITHOUT ROWID;"
        )
        db.executemany("INSERT INTO decisions VALUES(?,?,0)", current.items())
        db.commit()


def episode(root, fixture, template, old, now, mode, changed, sk, pipe):
    k = token_hex(24)
    with TemporaryDirectory(dir=root) as work:
        p = Path(work) / "bank.sqlite"
        r.clone(template, p)
        base = p.read_bytes()
        log = Path(str(p) + "-wal")
        with closing(cg.connect(p)) as db, closing(cg.connect(p)) as reader:
            if mode == "pinned":
                reader.execute("BEGIN")
                require(dict(r.rows(reader)) == now)
            for tick, values in ((1, old if changed else now), (0, now)):
                db.execute("BEGIN IMMEDIATE")
                db.executemany(
                    "UPDATE decisions SET packet=?,tick=? WHERE job=?",
                    [(v, tick, j) for j, v in values.items()],
                )
                db.commit()
            raw = log.read_bytes()
            binding = r.window(k, base, raw)
            packet = cg.sign(sk, r.MANIFEST, binding)
            pipe.send(("capture", packet, log))
            delivered = pipe.recv()
            # The evaluator saves a reference copy. Neither recovery path receives it.
            (root / "truth" / (k + ".wal")).write_bytes(raw)
            checkpoint = None
            if mode != "append":
                kind = "TRUNCATE" if mode == "truncate" else "RESTART"
                checkpoint = list(
                    db.execute("PRAGMA wal_checkpoint(" + kind + ")").fetchone()
                )
                require(checkpoint[0] == int(mode == "pinned"))
            sibling = token_hex(24)
            target = "narrow" if mode == "restart_one" else "unrelated"
            counts = [
                db.execute(
                    f"INSERT OR IGNORE INTO {target} VALUES(?)", (sibling,)
                ).rowcount
                for _ in range(2)
            ]
            require(counts == [1, 0])
            live = log.read_bytes()
            (root / "live" / (k + ".wal")).write_bytes(live)
            pipe.send(("recover", packet, log))
            issued = pipe.recv()
            require(log.read_bytes() == live)
            reader.rollback()
        closed = log.read_bytes() if log.exists() else b""
        require(not closed)
        with closing(sqlite3.connect(p)) as db:
            require(dict(r.rows(db)) == now)
            require(db.execute(f"SELECT * FROM {target}").fetchall() == [(sibling,)])
        return dict(
            id=k,
            fixture=fixture,
            mode=mode,
            changed=changed,
            packet=packet,
            delivered=delivered,
            issued=issued,
            checkpoint=checkpoint,
            live_hash=r.digest(live),
            live_size=len(live),
            closed_size=len(closed),
            sibling=sibling,
            counts=counts,
        )


def collect(root, limit=40):
    cg.rec.panel.check_version()
    root.mkdir()
    for d in ("truth", "live", "bases"):
        (root / d).mkdir()
    keys = {n: cg.Ed25519PrivateKey.generate() for n in "AWR"}
    sk = cg.Ed25519PrivateKey.generate()
    pub = sk.public_key().public_bytes_raw()
    (root / "writer.pub").write_bytes(pub)
    (root / "W.pub").write_bytes(keys["W"].public_key().public_bytes_raw())
    jobs, entries = prior.generate(
        root, limit, keys["A"].public_key().public_bytes_raw()
    )
    prior.original(root / "original", "dual", jobs, entries, keys)
    books = []
    for cut in ("opening", "sealed"):
        with closing(cg.rec.reader(root / "original" / cut / "W.sqlite")) as db:
            books.append(dict(db.execute("SELECT * FROM book")))
    with worker(root, pub) as pipe, (root / "windows.jsonl").open("x") as out:
        for i, fixture in enumerate(dict.fromkeys(x[0] for x in jobs.values())):
            chosen = [
                j
                for j, x in jobs.items()
                if x[0] == fixture and x[1] in ("cancel", "spend")
            ]
            old, now = [{j: b[j] for j in chosen} for b in books]
            template = root / "bases" / (fixture + ".sqlite")
            make_template(template, now)
            for m, mode in enumerate(MODES[i % len(MODES) :] + MODES[: i % len(MODES)]):
                for changed in (True, False) if (i + m) % 2 else (False, True):
                    cg.record(
                        out,
                        episode(
                            root, fixture, template, old, now, mode, changed, sk, pipe
                        ),
                    )
            print(fixture, "complete", flush=True)


def frozen(p):
    return sqlite3.connect(p.resolve().as_uri() + "?immutable=1&mode=ro", uri=True)


def ack(db, k, case, pk, binding):
    sig = db.execute(
        "SELECT signature FROM seals WHERE id=? AND arm=?", (k, case)
    ).fetchone()
    if not sig:
        return False
    pk.verify(sig[0], canonical(["METTLE:copy:v1", r.ACK, [binding, case]]))
    return True


def score(root, out):
    pk, witness = [
        cg.Ed25519PublicKey.from_public_bytes((root / (x + ".pub")).read_bytes())
        for x in ("writer", "holder")
    ]
    results = []
    cache = {}
    with (
        frozen(root / "archive.sqlite") as db,
        frozen(root / "recovered.sqlite") as restored,
        (root / "windows.jsonl").open() as f,
    ):
        for t in map(json.loads, f):
            k = t["id"]
            template = root / "bases" / (t["fixture"] + ".sqlite")
            packet = t["packet"]
            b = cg.verify(pk, r.MANIFEST, packet)
            require(b and b[0] == k)
            live = (root / "live" / (k + ".wal")).read_bytes()
            require(r.digest(live) == t["live_hash"])
            for case in r.CASES:
                parts = r.parts(db, k, case)
                closed, complete = r.assess(
                    template, packet, pk, parts, cache=cache, expected=k
                )
                online, available = r.assess(
                    template, packet, pk, parts, live, cache, expected=k
                )
                retained = ack(db, k, case, witness, b)
                delivered = case in t["delivered"]
                if delivered:
                    require(
                        cg.verify(witness, r.ACK, t["delivered"][case]) == [b, case]
                    )
                late = ack(restored, k, case, witness, b)
                require(available == late == (case in t["issued"]))
                if late:
                    require(
                        r.assess(
                            template,
                            packet,
                            pk,
                            r.parts(restored, k, case),
                            cache=cache,
                            expected=k,
                        )
                        == (online, True)
                    )
                require(
                    online in ("unknown", "broken" if t["changed"] else "continuous")
                )
                results.append(
                    dict(
                        fixture=t["fixture"],
                        mode=t["mode"],
                        changed=int(t["changed"]),
                        arm=case,
                        acknowledged=int(retained),
                        received=int(delivered),
                        closed=closed,
                        archive_complete=int(complete),
                        live=online,
                        recovered=int(late),
                        same_generation=int(live[16:24].hex() == b[2]),
                        long_enough=int(len(live) >= b[4]),
                        prefix_match=int(r.digest(live[: b[3]]) == b[5]),
                        suffix_match=int(r.digest(live[b[3] : b[4]]) == b[6]),
                    )
                )
    table(out, results)
    print(
        len(results),
        "retention views",
        sum(x["recovered"] for x in results),
        "recovered",
        flush=True,
    )


if __name__ == "__main__":
    target = Path(sys.argv[1]).resolve()
    if sys.argv[2:3] == ["--score"]:
        score(target, Path(sys.argv[3]))
    else:
        collect(target, *map(int, sys.argv[2:]))
        score(target, target / "results.csv")
