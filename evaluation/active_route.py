"""Suite 13: retaining an original WAL while an active route changes."""

from contextlib import closing, contextmanager, ExitStack
import json
import multiprocessing
import os
from pathlib import Path
from secrets import token_hex
import sqlite3
import sys
from tempfile import TemporaryDirectory

from evaluation import (
    commit_retention as r,
    commit_retention_study as prior,
    copy_guard as cg,
)
from evaluation.agency_results import table
from evaluation.evidence import require
from evaluation.reader_overlap import SOURCE
from evaluation.write_history import boundaries

MODES = ("stable", "permanent", "return", "open_return")
POLICIES = ("original", "route", "writer")
DOMAIN = "active-route-v1"


def file_of(db):
    return Path(db.execute("pragma database_list").fetchone()[2]).resolve()


def observe(db):
    path = file_of(db)
    return [
        os.getpid(),
        path.parent.name,
        path.stat().st_ino,
        r.digest(b"".join(v for _, v in r.rows(db))),
    ]


def reader(pipe):
    with pipe:
        while (path := pipe.recv()) is not None:
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
                db.execute("BEGIN")
                pipe.send(observe(db))
                require(pipe.recv() == "check")
                pipe.send(observe(db))
                require(pipe.recv() == "release")
            pipe.send("closed")


@contextmanager
def process():
    ctx = multiprocessing.get_context("spawn")
    master, child = ctx.Pipe()
    p = ctx.Process(target=reader, args=(child,))
    p.start()
    child.close()
    try:
        yield master
    finally:
        master.send(None)
        master.close()
        p.join()
        require(p.exitcode == 0)


def switch(root, name):
    tmp = root / "next"
    tmp.symlink_to(name, target_is_directory=True)
    tmp.replace(root / "current")


def write(db, values, tick):
    db.execute("BEGIN IMMEDIATE")
    db.executemany(
        "update decisions set packet=?,tick=? where job=?",
        [(v, tick, j) for j, v in values.items()],
    )
    db.commit()


def wal(path):
    return Path(str(path) + "-wal").read_bytes()


def episode(root, template, now, old, workers, mode, policy, changed, kind):
    key, sibling = token_hex(24), token_hex(24)
    with TemporaryDirectory(dir=root) as tmp, ExitStack() as stack:
        home = Path(tmp)
        alias = home / "current" / "bank.sqlite"
        a = home / "A" / alias.name
        base = []
        for name in "AB":
            path = home / name / alias.name
            path.parent.mkdir()
            r.clone(template, path)
            base.append(r.digest(path.read_bytes()))
            db = stack.enter_context(closing(cg.connect(path)))
            write(db, now, 1)
            write(db, now, 0)
        require(base[0] == base[1])
        switch(home, "A")
        original = wal(a)
        pins = []

        def pin(pipe, path):
            pipe.send(path)
            rec = pipe.recv()
            require(rec[2] == path.stat().st_ino)
            pins.append(rec)

        for pipe in workers[:2]:
            pin(pipe, alias)
        if mode != "stable":
            switch(home, "B")
        writer = stack.enter_context(closing(cg.connect(alias)))
        bound = file_of(writer)
        require(bound.samefile(alias))
        if mode == "open_return":
            switch(home, "A")
        if policy != "original":
            pin(workers[2], alias if policy == "route" else bound)
        require(len({x[0] for x in pins}) == len(pins))
        observations = []
        for values, tick in ((old if changed else now, 1), (now, 0)):
            write(writer, values, tick)
            with closing(cg.connect(alias)) as route:
                observations.append([observe(route), observe(writer)])
        if mode == "return":
            switch(home, "A")
        truth = wal(bound)
        cuts = boundaries(truth)
        require(len(cuts) == 4)
        cp = list(writer.execute("pragma wal_checkpoint(" + kind + ")").fetchone())
        counts = [
            writer.execute(
                "insert or ignore into unrelated values(?)", (sibling,)
            ).rowcount
            for _ in range(2)
        ]
        require(counts == [1, 0])
        with closing(cg.connect(alias)) as route, closing(cg.connect(bound)) as fresh:
            closing_views = [observe(route), observe(fresh)]
            require(dict(r.rows(route)) == dict(r.rows(fresh)) == now)
            require(fresh.execute("select * from unrelated").fetchall() == [(sibling,)])
            visible = route.execute("select * from unrelated").fetchall() == [
                (sibling,)
            ]
        evidence = dict(
            original=original,
            retained=wal(a)[: len(original)],
            truth=truth,
            live=wal(bound),
        )
        for label, data in evidence.items():
            (root / label / key).write_bytes(data)
        for pipe, item in zip(workers, pins):
            pipe.send("check")
            require(pipe.recv() == item)
            pipe.send("release")
            require(pipe.recv() == "closed")
        return dict(
            key=key,
            fixture=template.stem,
            mode=mode,
            policy=policy,
            changed=changed,
            kind=kind,
            base=base[0],
            pins=pins,
            observations=observations,
            closing=closing_views,
            cp=cp,
            counts=counts,
            sibling=sibling,
            visible=visible,
            cuts=cuts,
            hashes={label: r.digest(data) for label, data in evidence.items()},
        )


def collect(root, panel, limit=40):
    require(panel in ("run", "repeat"))
    src = SOURCE / panel
    root.mkdir()
    for name in ("original", "retained", "truth", "live"):
        (root / name).mkdir()
    sk = cg.Ed25519PrivateKey.generate()
    (root / "observer.pub").write_bytes(sk.public_key().public_bytes_raw())
    with closing(prior.frozen(src / "original/opening/W.sqlite")) as db:
        book = dict(db.execute("select * from book"))
    with ExitStack() as stack, (root / "records.jsonl").open("x") as stream:
        workers = [stack.enter_context(process()) for _ in range(3)]
        for i, template in enumerate(sorted((src / "bases").glob("*.sqlite"))[:limit]):
            with closing(prior.frozen(template)) as db:
                now = dict(r.rows(db))
            old = {j: book[j] for j in now}
            require(len(old) == 2 and all(old[j] != now[j] for j in now))
            kind = ("RESTART", "TRUNCATE")[(i + (panel == "repeat")) % 2]
            for j, mode in enumerate(MODES[i % 4 :] + MODES[: i % 4]):
                for h, policy in enumerate(POLICIES[i % 3 :] + POLICIES[: i % 3]):
                    for changed in (True, False) if (i + j + h) % 2 else (False, True):
                        row = episode(
                            root,
                            template,
                            now,
                            old,
                            workers,
                            mode,
                            policy,
                            changed,
                            kind,
                        )
                        cg.record(stream, cg.sign(sk, DOMAIN, dict(row, panel=panel)))
            print(i + 1, template.stem, flush=True)


def verdict(now, reads):
    if any(x is not None and x != now for x in reads):
        return "broken"
    return "continuous" if len(reads) == 2 and None not in reads else "unknown"


def score(root, out):
    pk = cg.Ed25519PublicKey.from_public_bytes((root / "observer.pub").read_bytes())
    rows = []
    for line in (root / "records.jsonl").read_text().splitlines():
        t = cg.verify(pk, DOMAIN, json.loads(line))
        require(t)
        k = t["key"]
        template = SOURCE / t["panel"] / "bases" / (t["fixture"] + ".sqlite")
        with closing(prior.frozen(template)) as db:
            now = r.rows(db)
        held = (root / "retained" / k).read_bytes()
        live = (root / "live" / k).read_bytes()
        hashes = t["hashes"]
        require(
            r.digest(held) == hashes["retained"] and r.digest(live) == hashes["live"]
        )
        first, second, third, end = t["cuts"]
        original = r.digest(held) == hashes["original"] and boundaries(held) == [
            first,
            second,
        ]
        if original:
            require(
                all(
                    r.replay(template, [k, t["base"], None, first], held[:cut]) == now
                    for cut in (first, second)
                )
            )
        active = r.digest(live[:end]) == hashes["truth"]
        recovered = []
        if active:
            require(boundaries(live[:end]) == t["cuts"])
            recovered = [
                r.replay(template, [k, t["base"], None, third], live[:cut])
                for cut in (third, end)
            ]
        start = t["pins"][0]
        observed = t["observations"]
        route = verdict(start[3], [x[0][3] for x in observed])
        writer = verdict(start[3], [x[1][3] for x in observed])
        require(writer == ("broken" if t["changed"] else "continuous"))
        history = verdict(now, recovered)
        require(history in ("unknown", writer))
        rows.append(
            dict(
                fixture=t["fixture"],
                kind=t["kind"],
                mode=t["mode"],
                policy=t["policy"],
                changed=int(t["changed"]),
                original=int(original),
                active=int(active),
                busy=t["cp"][0],
                route=route,
                writer=writer,
                history=history,
                route_matches=int(all(x[0][2] == x[1][2] for x in observed)),
                closing_original=int(t["closing"][0][2] == start[2]),
                visible=int(t["visible"]),
            )
        )
    table(out, rows)
    print(len(rows), "windows", sum(x["active"] for x in rows), "active logs recovered")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    collect(root, sys.argv[2], *map(int, sys.argv[3:]))
    score(root, root / "results.csv")
