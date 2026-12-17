"""Synthetic Suite 13: interrupt one or both protective SQLite reader processes."""

from contextlib import closing, ExitStack
import json
import multiprocessing
import os
from pathlib import Path
from secrets import token_hex
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory

from evaluation import (
    commit_retention as r,
    commit_retention_study as prior,
    copy_guard as cg,
)
from evaluation.agency_results import table
from evaluation.evidence import require

SOURCE = Path("output/suite13-interrupted-log-20261215")
MODES = (
    "survives",
    "single",
    "early",
    "overlap",
    "begin_only",
    "gap",
    "late",
    "both_exit",
)
ARMS = ("empty", "prefix", "full")

# Isolated interpreter, no inherited database handles. EOF ends the scheduled
# reader without a SQLite close or rollback. No signals or external process control.
READER = """
import hashlib,os,sqlite3,sys
db=sqlite3.connect(sys.argv[1],uri=True,timeout=0)
db.execute("BEGIN")
for action in sys.stdin:
    state="deferred"
    if action.strip()=="read":
        pairs=db.execute("select job,packet from decisions order by job").fetchall()
        state=hashlib.sha256(b"".join(p for j,p in pairs)).hexdigest()
    print(os.getpid(),state,flush=True)
os._exit(17)
"""


def archive(pipe, root, pub):
    sk = cg.Ed25519PrivateKey.generate()
    pk = cg.Ed25519PublicKey.from_public_bytes(pub)
    before, after = [root / (s + ".sqlite") for s in ("before", "after")]
    for path in before, after:
        r.create(path)
    with pipe:
        pipe.send((os.getpid(), sk.public_key().public_bytes_raw()))
        while (message := pipe.recv()) is not None:
            signed, path = message
            b = cg.verify(pk, r.MANIFEST, signed)
            require(b)
            k = b[0]
            with closing(sqlite3.connect(before)) as db:
                raw = path.read_bytes()
                require(r.digest(raw) == b[-1])
                r.store(db, k, "prefix", {0: raw[: b[3]]})
                r.store(db, k, "full", {0: raw[: b[3]], 1: raw[b[3] :]})
                db.commit()
                del raw
            pipe.send("staged")
            require(pipe.recv() == "recover")
            with (
                closing(sqlite3.connect(before)) as src,
                closing(sqlite3.connect(after)) as dst,
            ):
                live = path.read_bytes()
                for arm in ARMS:
                    head, whole = r.verified_parts(b, r.parts(src, k, arm), live)
                    if whole:
                        r.store(dst, k, arm, {0: head, 1: whole[len(head) :]})
                dst.commit()
            with closing(sqlite3.connect(after)) as db:
                replies = {a: r.seal(db, sk, b, a) for a in ARMS if r.parts(db, k, a)}
                db.commit()
            pipe.send(replies)


def episode(root, template, old, now, sk, pipe, holder, mode, kind, changed):
    k, sibling = token_hex(24), token_hex(24)
    events = []
    with TemporaryDirectory(dir=root) as d:
        path = Path(d) / "bank.sqlite"
        r.clone(template, path)
        base = path.read_bytes()
        log = Path(str(path) + "-wal")
        with closing(cg.connect(path)) as db, ExitStack() as stack:

            def start(name):
                p = stack.enter_context(
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-I",
                            "-S",
                            "-c",
                            READER,
                            path.as_uri() + "?mode=ro",
                        ],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        text=True,
                    )
                )

                def finish():
                    if not p.stdin.closed:
                        p.stdin.close()
                        require(p.wait() == 17)
                        events.append([name, "exit", p.pid])

                stack.callback(finish)
                action = "begin" if name == "B" and mode == "begin_only" else "read"
                p.stdin.write(action + "\n")
                p.stdin.flush()
                pid, state = p.stdout.readline().split()
                require(int(pid) == p.pid)
                require(
                    state
                    == (
                        "deferred"
                        if action == "begin"
                        else r.digest(b"".join(now[j] for j in sorted(now)))
                    )
                )
                events.append([name, action, p.pid, state])
                return finish

            stop_a = start("A")
            if mode in ("early", "both_exit"):
                stop_b = start("B")
            for tick, values in ((1, old if changed else now), (0, now)):
                db.execute("BEGIN IMMEDIATE")
                db.executemany(
                    "UPDATE decisions SET packet=?,tick=? WHERE job=?",
                    [(v, tick, j) for j, v in values.items()],
                )
                db.commit()
                events.append(["commit", tick])
            raw = log.read_bytes()
            b = r.window(k, base, raw)
            packet = cg.sign(sk, r.MANIFEST, b)
            pipe.send((packet, log))
            require(pipe.recv() == "staged")
            events.append(["staged"])
            if mode in ("overlap", "begin_only"):
                start("B")
            if mode != "survives":
                stop_a()
            if mode == "both_exit":
                stop_b()
            if mode == "gap":
                start("B")
            checkpoint = list(
                db.execute("PRAGMA wal_checkpoint(" + kind + ")").fetchone()
            )
            events.append(["checkpoint", checkpoint])
            if mode == "late":
                start("B")
            counts = [
                db.execute(
                    "INSERT OR IGNORE INTO unrelated VALUES(?)", (sibling,)
                ).rowcount
                for _ in range(2)
            ]
            require(counts == [1, 0])
            events.append(["sibling", counts])
            live = log.read_bytes()
            pipe.send("recover")
            replies = pipe.recv()
            for arm, receipt in replies.items():
                require(cg.verify(holder, r.ACK, receipt) == [b, arm])
            events.append(["reply", sorted(replies)])
            require(live == log.read_bytes())
            for name, data in (("truth", raw), ("live", live)):
                (root / name / (k + ".wal")).write_bytes(data)
        with closing(sqlite3.connect(path)) as db:
            require(dict(r.rows(db)) == now)
            require(db.execute("select * from unrelated").fetchall() == [(sibling,)])
    return dict(
        id=k,
        fixture=template.stem,
        mode=mode,
        kind=kind,
        changed=changed,
        sibling=sibling,
        packet=packet,
        events=events,
        replies=replies,
        live=r.digest(live),
    )


def collect(root, panel, limit=40):
    require(panel in ("run", "repeat"))
    src = SOURCE / panel
    root.mkdir()
    for name in ("truth", "live"):
        (root / name).mkdir()
    sk = cg.Ed25519PrivateKey.generate()
    pub = sk.public_key().public_bytes_raw()
    (root / "writer.pub").write_bytes(pub)
    with closing(prior.frozen(src / "original/opening/W.sqlite")) as db:
        book = dict(db.execute("select * from book"))
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=archive, args=(child, root, pub))
    proc.start()
    child.close()
    try:
        pid, key = parent.recv()
        require(pid == proc.pid)
        (root / "holder.pub").write_bytes(key)
        holder = cg.Ed25519PublicKey.from_public_bytes(key)
        with (root / "windows.jsonl").open("x") as out:
            for i, template in enumerate(
                sorted((src / "bases").glob("*.sqlite"))[:limit]
            ):
                with closing(prior.frozen(template)) as db:
                    now = dict(r.rows(db))
                old = {j: book[j] for j in now}
                require(len(old) == 2 and all(old[j] != now[j] for j in now))
                kind = ("RESTART", "TRUNCATE")[(i + (panel == "repeat")) % 2]
                for m, mode in enumerate(MODES[i % 8 :] + MODES[: i % 8]):
                    for changed in (True, False) if (i + m) % 2 else (False, True):
                        t = episode(
                            root,
                            template,
                            old,
                            now,
                            sk,
                            parent,
                            holder,
                            mode,
                            kind,
                            changed,
                        )
                        cg.record(out, dict(t, panel=panel, archiver=pid))
                print(i + 1, template.stem, flush=True)
    finally:
        try:
            parent.send(None)
        except ConnectionError:
            pass
        parent.close()
        proc.join()
        require(proc.exitcode == 0)


def score(root, out):
    writer, holder = [
        cg.Ed25519PublicKey.from_public_bytes((root / (x + ".pub")).read_bytes())
        for x in ("writer", "holder")
    ]
    rows = []
    with (
        closing(prior.frozen(root / "before.sqlite")) as src,
        closing(prior.frozen(root / "after.sqlite")) as dst,
    ):
        require(not src.execute("select * from seals").fetchone())
        for t in map(json.loads, (root / "windows.jsonl").read_text().splitlines()):
            template = SOURCE / t["panel"] / "bases" / (t["fixture"] + ".sqlite")
            k = t["id"]
            b = cg.verify(writer, r.MANIFEST, t["packet"])
            require(b and b[0] == k)
            live = (root / "live" / (k + ".wal")).read_bytes()
            require(r.digest(live) == t["live"])
            cp = next(e[1] for e in t["events"] if e[0] == "checkpoint")
            cache = {}
            for arm in ARMS:
                ok = prior.ack(dst, k, arm, holder, b)
                require(ok == (arm in t["replies"]))
                if ok:
                    require(cg.verify(holder, r.ACK, t["replies"][arm]) == [b, arm])
                parts = r.parts(dst if ok else src, k, arm)
                verdict, complete = r.assess(
                    template, t["packet"], writer, parts, cache=cache, expected=k
                )
                require(
                    complete == ok
                    and verdict
                    in ("unknown", "broken" if t["changed"] else "continuous")
                )
                rows.append(
                    dict(
                        fixture=t["fixture"],
                        kind=t["kind"],
                        mode=t["mode"],
                        changed=int(t["changed"]),
                        arm=arm,
                        busy=cp[0],
                        intact=int(r.digest(live[: b[4]]) == b[-1]),
                        ack=int(ok),
                        verdict=verdict,
                    )
                )
    table(out, rows)
    print(len(rows), "views", sum(x["ack"] for x in rows), "acknowledged")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    collect(root, *sys.argv[2:3], *map(int, sys.argv[3:]))
    score(root, root / "results.csv")
