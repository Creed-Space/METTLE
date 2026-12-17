"""Collect synthetic Suite 13 recovery observations. No inference or external effects."""

from contextlib import closing
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

from evaluation import commit_recovery as rec
from evaluation.agency_holdout import CASES
from evaluation.evidence import require

PAIRS = (("receiver", "receipt"), ("issuer", "evidence"), ("bundle", "replacement"))
ORDERS = (*PAIRS, *(p[::-1] for p in PAIRS), ("refresh", "refresh"))
START = {"live": "original"}


def fixtures():
    for i, c in enumerate(CASES):
        if c.style == 0:
            for s in (3, c.peer):
                yield f"{i}_{s}", i, s


def schedules(n):
    for m, (surface, (a, b)) in enumerate(product(("live", "reserve"), ORDERS)):
        group = f"{n}_{surface}_{a}_{b}"
        for offset in range(3):
            yield group, surface, a, b, 1 + (n + m + offset) % 3


def routes(db):
    [(live, reserve)] = db.execute("SELECT live,reserve FROM plan")
    require(live in rec.IMAGES and (reserve is None or reserve in rec.IMAGES))
    return {"live": live} if reserve is None else {"live": live, "reserve": reserve}


def version(db):
    return db.execute("PRAGMA data_version").fetchone()[0]


def initialise(file):
    with closing(sqlite3.connect(file)) as db, db:
        require(db.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",))
        db.execute("CREATE TABLE plan(live TEXT NOT NULL,reserve TEXT)")
        db.execute("INSERT INTO plan VALUES('original',NULL)")


def retain(db, tmp, images):
    """Take a real recovery snapshot after COMMIT. Deduplicate only byte-identical backups."""
    p = tmp / "backup.sqlite"
    with closing(sqlite3.connect(p)) as target:
        db.backup(target)
    key = sha256(p.read_bytes()).hexdigest()
    saved = images / (key + ".sqlite")
    if saved.exists():
        require(saved.read_bytes() == p.read_bytes())
        p.unlink()
    else:
        p.rename(saved)
    return key


def read_images(home, row, paths):
    return {
        slot: rec.observe(rec.View(home, name), row) for slot, name in paths.items()
    }


def record(stream, evidence):
    stream.write(json.dumps(evidence, sort_keys=True, separators=(",", ":")) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def episode(home, row, schedule, cuts):
    group, surface, a, b, first = schedule
    require(surface in ("live", "reserve") and (a, b) in ORDERS and first in (1, 2, 3))
    name = f"{group}_{first}"
    t = rec.original(row).attempt
    private, external, sql, versions = [], [], [], []
    reset = START.get(surface)
    with TemporaryDirectory(dir=home) as path:
        tmp = Path(path)
        p = tmp / "catalogue.sqlite"
        initialise(p)
        with (
            closing(sqlite3.connect(p, isolation_level=None)) as writer,
            closing(rec.reader(p)) as reader,
        ):
            require(writer.execute("PRAGMA synchronous").fetchone()[0] >= 2)
            opening = routes(reader)
            raw_open = sha256(p.read_bytes()).hexdigest()
            initial = read_images(home, row, opening)
            require(
                opening == START and rec.state(row, initial["live"]) == "continuous"
            )
            versions.append(version(reader))
            writer.set_trace_callback(sql.append)
            writer.execute("BEGIN IMMEDIATE")
            for k, value in enumerate((a, reset, b, reset), start=1):
                require(
                    writer.execute(f"UPDATE plan SET {surface}=?", (value,)).rowcount
                    == 1
                )
                pending = routes(writer)
                private.append([pending, read_images(home, row, pending)])
                external.append(routes(reader))
                if k not in (first, 4):
                    continue
                writer.execute("COMMIT")
                cut = len(versions)
                versions.append(version(reader))
                observed = routes(reader)
                snapshot = retain(reader, tmp, home.parent / "cuts")
                with closing(rec.reader(p)) as fresh:
                    require(routes(fresh) == observed)
                readings = read_images(home, row, observed)
                reports = [
                    [[name, t, cut, slot, image], readings[slot]]
                    for slot, image in observed.items()
                ]
                record(
                    cuts,
                    dict(
                        run=name,
                        cut=cut,
                        step=k,
                        snapshot=snapshot,
                        reports=reports,
                        catalogue=sha256(p.read_bytes()).hexdigest(),
                    ),
                )
                if k != 4:
                    writer.execute("BEGIN IMMEDIATE")
        # New connection after both original handles have closed. Never infer from the last cut.
        with closing(rec.reader(p)) as cold:
            closing_paths = routes(cold)
            final = read_images(home, row, closing_paths)
        return dict(
            run=name,
            opening=opening,
            initial=initial,
            private=private,
            external=external,
            versions=versions,
            sql=sql,
            closing=closing_paths,
            final=final,
            raw_open=raw_open,
            raw_close=sha256(p.read_bytes()).hexdigest(),
        )


def collect(root):
    rec.panel.check_version()
    root.mkdir()
    (root / "cuts").mkdir()
    with (
        (root / "commits.jsonl").open("x") as cuts,
        (root / "histories.jsonl").open("x") as histories,
    ):
        for n, (key, i, s) in enumerate(fixtures()):
            home = root / key
            row = rec.fixture(home, i, s)
            with (home / "anchor.json").open("x") as out:
                record(out, row)
            with (home / "probes.jsonl").open("x") as out:
                for image in rec.IMAGES:
                    record(out, rec.redeliver(rec.View(home, image), row))
            for schedule in schedules(n):
                record(histories, episode(home, row, schedule, cuts))
            print(key, "complete", flush=True)


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
