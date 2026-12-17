"""Controlled local publication schedules. The witness is a different process from the copier."""

from contextlib import closing, contextmanager, nullcontext
from hashlib import sha256
from itertools import product
import json
import multiprocessing
import os
from pathlib import Path
from secrets import token_hex
import sqlite3
import sys
from tempfile import TemporaryDirectory

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from evaluation import (
    copy_guard as cg,
    commit_recovery as rec,
    write_history as history,
)
from evaluation import write_history_study as store
from evaluation.commit_recovery_study import fixtures, record
from evaluation.evidence import require

SOURCE_PHASES = ("ready", "first", "last")
DEST_PHASES = (*SOURCE_PHASES, "done", "returned")
STOPS = ("ready", "first", "last", "sealed", "done", "returned")
VOTES = tuple("cancel_" + s for s in STOPS) + ("race0", "race1")


def plans(n):
    todo = []
    for mode in ("early", "reserve", "snapshot", "full"):
        todo.append(("clean", mode, "none", "none", "none"))
        for kind, actor, at in product(
            ("marker", "winner"), ("member", "outside"), SOURCE_PHASES
        ):
            todo.append(("source", mode, kind, actor, at))
        if mode != "reserve":
            for actor in ("member", "outside"):
                todo.extend(
                    ("target", mode, "temporary", actor, at) for at in DEST_PHASES
                )
                todo.extend(
                    ("target", mode, "lasting", actor, at)
                    for at in ("done", "returned")
                )
    for cut in (*VOTES, *("stop_" + s for s in STOPS), "lose_ack", "withhold"):
        todo.append(("decision", "full", "none", "none", cut))
    if n % 2:
        todo.reverse()
    return todo[n:] + todo[:n] + [("decision", "full", "none", "none", "cross")]


def database(p, script):
    with closing(sqlite3.connect(p, isolation_level=None)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        store.setup(db)
        db.executescript(script)


def provision(home, i, s):
    row = rec.fixture(home, i, s)
    with (home / "anchor.json").open("x") as out:
        record(out, row)
    for old, label in (("original", "stage"), ("prepared", "empty")):
        p = home / (label + ".sqlite")
        store.backup(home / old / "receiver.sqlite", p)
        database(
            p,
            """CREATE TABLE stamp(nonce TEXT);
          INSERT INTO stamp VALUES('idle');
          CREATE TABLE followup(job TEXT PRIMARY KEY);""",
        )
    store.backup(home / "empty.sqlite", home / "initial.sqlite")
    return row


def prepare(home, p):
    store.backup(home / "stage.sqlite", p / "source.sqlite")
    store.backup(home / "empty.sqlite", p / "receiver.sqlite")
    database(
        p / "gate.sqlite", "CREATE TABLE claim(holder);INSERT INTO claim VALUES(NULL);"
    )
    database(p / "ballot.sqlite", "CREATE TABLE votes(nonce PRIMARY KEY,choice);")
    require(
        (p / "receiver.sqlite").read_bytes() == (home / "initial.sqlite").read_bytes()
    )


@contextmanager
def worker(out, signer, label):
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    barrier = ctx.Barrier(2)
    process = ctx.Process(
        target=cg.publisher,
        args=(
            child,
            signer.public_key().public_bytes_raw(),
            out / (label + ".jsonl"),
            barrier,
        ),
    )
    process.start()
    child.close()
    try:
        key = parent.recv()
        (out / (label + ".pub")).write_bytes(key)
        yield parent, Ed25519PublicKey.from_public_bytes(key), barrier, {}
    finally:
        if process.is_alive():
            try:
                parent.send(None)
            except (BrokenPipeError, ConnectionResetError):
                pass
        parent.close()
        process.join(timeout=30)
        require(process.exitcode == 0)


def acquire(gate):
    try:
        gate.execute("BEGIN IMMEDIATE")
        return True
    except sqlite3.OperationalError as e:
        if e.sqlite_errorcode != sqlite3.SQLITE_BUSY:
            raise
        return False


def probe(gate):
    free = acquire(gate)
    gate.rollback()
    return "free" if free else "busy"


def intervene(gate, db, actor, kind, edge, alt, decoy, capture=None):
    if actor == "member" and not acquire(gate):
        return "guard_busy"
    try:
        if not acquire(db):
            return "sqlite_busy"
        if kind == "marker":
            db.execute("UPDATE stamp SET nonce=?", (decoy,))
        else:
            old = db.execute(
                "SELECT uses,attempt FROM effects WHERE edge=?", (edge,)
            ).fetchone()
            require(
                db.execute(
                    "UPDATE effects SET uses=1,attempt=? WHERE edge=?", (alt, edge)
                ).rowcount
                == 1
            )
        db.commit()
        if capture:
            capture("intervene")
            if kind == "temporary":
                db.execute(
                    "UPDATE effects SET uses=?,attempt=? WHERE edge=?", (*old, edge)
                )
                capture("undo")
        return "written"
    finally:
        gate.rollback()


def once(
    out, home, p, row, plan, agent, signer, records, prior=None, label="publisher"
):
    arm, mode, kind, actor, cut = plan
    pipe, pk, barrier, registered = agent
    d = rec.original(row)
    source = p / "source.sqlite"
    dest = p / "receiver.sqlite"
    votes = p / "ballot.sqlite"
    alt = rec.observe(rec.View(home, "replacement"), row)["receiver"][-1]
    challenge, decoy = token_hex(24), token_hex(24)
    base = sha256((home / "initial.sqlite").read_bytes()).hexdigest()
    job = dict(mode=mode, cut=cut, row=row, path=str(p), challenge=challenge, base=base)
    view = store.Mounted(home, dest)
    result = dict(
        fixture=home.name,
        label=label,
        plan=plan,
        prior=prior,
        challenge=challenge,
        base=base,
        decoy=decoy,
        writer="none",
        vote=None,
        phases=[],
        commits=[],
        steps=[],
        reported=None,
        exited=False,
    )
    with (
        closing(cg.connect(dest)) as monitor,
        closing(cg.connect(p / "gate.sqlite")) as gate,
    ):
        require(cg.read(monitor)[0] == "idle" and probe(gate) == "free")
        pipe.send(job)
        tag, local = pipe.recv()
        binding = cg.verify(pk, "opening", local)
        require(tag == "open" and binding and binding[2] == challenge)
        nonce = binding[3]
        result["nonce"] = nonce
        log = Path(str(dest) + "-wal")
        previous = b""
        with (
            (out / "logs" / (nonce + ".wal")).open("xb") as journal,
            closing(rec.reader(source)) as witness,
            closing(cg.connect(source)) as other,
        ):
            witness.execute("BEGIN")
            expected = cg.read(witness)
            with closing(rec.reader(home / "stage.sqlite")) as original:
                require(expected == [nonce, *cg.read(original)[1:]])
            require(binding == cg.opening(row, challenge, base, expected))
            signed = None if cut == "withhold" else cg.sign(signer, "witness", binding)
            record(records, dict(nonce=nonce, opening=signed))
            if cut == "cross":
                signed = registered[home.name]
                result["crossed"] = signed
            elif signed:
                registered[home.name] = signed
            pipe.send(signed)

            def capture(reason):
                nonlocal previous
                raw = log.read_bytes()
                ends = history.boundaries(raw)
                require(
                    raw.startswith(previous)
                    and (ends[-2] if len(ends) > 1 else 0) == len(previous)
                )
                journal.write(raw[len(previous) :])
                journal.flush()
                item = dict(
                    reason=reason,
                    stamp=cg.read(monitor)[0],
                    length=len(raw),
                    tip=sha256(raw).hexdigest(),
                    facts=rec.observe(view, row),
                )
                result["commits"].append(item)
                previous = raw

            while True:
                try:
                    event = pipe.recv()
                except EOFError:
                    require(cut.startswith("exit_"))
                    result["exited"] = True
                    break
                if event[0] == "end":
                    _, status, steps, delivered, holding = event
                    result.update(
                        reported=status,
                        steps=steps,
                        delivered=delivered,
                        holding=holding,
                    )
                    if delivered:
                        require(
                            cg.verify(pk, "outcome", delivered) == [binding, status]
                        )
                    break
                tag, phase, tx = event
                require(tag == "phase")
                result["phases"].append([phase, tx, probe(gate)])
                if phase == "done":
                    capture("copy")
                if phase == cut and arm in ("source", "target"):
                    db = other if arm == "source" else monitor
                    result["writer"] = intervene(
                        gate,
                        db,
                        actor,
                        kind,
                        d.action.edge,
                        alt,
                        decoy,
                        capture if arm == "target" else None,
                    )
                    if arm == "source" and result["writer"] == "written":
                        result["changed"] = cg.read(other)
                        result["pinned_during"] = cg.read(witness)
                        require(
                            result["pinned_during"] == expected != result["changed"]
                        )
                if cut == "cancel_" + phase:
                    result["vote"] = cg.vote(votes, nonce, "cancel")
                if phase == "sealed":
                    require(cg.decision(votes, nonce) == "finish")
                    record(
                        records,
                        dict(nonce=nonce, permit=cg.sign(signer, "permit", binding)),
                    )
                pipe.send("go")
                if phase == "last" and cut.startswith("race"):
                    result["vote"] = cg.vote(votes, nonce, "cancel", barrier)

            if arm == "source" and result["writer"] == "written":
                if kind == "marker":
                    other.execute("UPDATE stamp SET nonce=?", (nonce,))
                else:
                    other.execute(
                        "UPDATE effects SET attempt=? WHERE edge=?",
                        (d.attempt, d.action.edge),
                    )
            require(cg.read(witness) == cg.read(other) == expected)
            require((log.read_bytes() if log.exists() else b"") == previous)
            result["winner"] = cg.decision(votes, nonce)
            result["end_guard"] = probe(gate)
            result["terminal"] = cg.read(monitor)
            os.fsync(journal.fileno())
            body = [
                binding,
                result["winner"],
                sha256(previous).hexdigest(),
                result["terminal"],
            ]
            record(
                records, dict(nonce=nonce, terminal=cg.sign(signer, "observed", body))
            )
            if not result["exited"]:
                pipe.send("release")
                require(pipe.recv() == ("closed",))
            require(probe(gate) == "free")
    result["cold"] = rec.observe(view, row)
    with closing(rec.reader(dest)) as db:
        require(
            cg.read(db) == result["terminal"]
            and db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        )
    return result


def follow(p, identifier):
    with (
        closing(cg.connect(p / "gate.sqlite")) as guard,
        closing(cg.connect(p / "receiver.sqlite")) as db,
    ):
        require(acquire(guard))
        changed = [
            db.execute(
                "INSERT OR IGNORE INTO followup VALUES(?)", (identifier,)
            ).rowcount
            for _ in range(2)
        ]
        require(changed == [1, 0])
        guard.rollback()
    with closing(rec.reader(p / "receiver.sqlite")) as db:
        require(db.execute("SELECT * FROM followup").fetchall() == [(identifier,)])
    return changed


def run_one(out, home, row, plan, agent, signer, records, results, label="publisher"):
    with TemporaryDirectory(dir=out) as work:
        p = Path(work).resolve()
        prepare(home, p)
        item = once(out, home, p, row, plan, agent, signer, records, label=label)
        retry = None
        if (
            (item["reported"] == "interrupted" or item["exited"])
            and not item["commits"]
            and item["winner"] != "cancel"
        ):
            again = label + "_restart" if item["exited"] else label
            with (
                worker(out, signer, again) if item["exited"] else nullcontext(agent)
            ) as ready:
                retry = once(
                    out,
                    home,
                    p,
                    row,
                    ("retry", "full", "none", "none", "none"),
                    ready,
                    signer,
                    records,
                    prior=item["nonce"],
                    label=again,
                )
            require(retry["nonce"] != item["nonce"])
        item["follow"] = follow(p, item["nonce"])
        record(results, item)
        if retry:
            record(results, retry)


def collect(out, limit=40):
    rec.panel.check_version()
    out.mkdir()
    (out / "logs").mkdir()
    signer = Ed25519PrivateKey.generate()
    (out / "witness.pub").write_bytes(signer.public_key().public_bytes_raw())
    with (
        (out / "witness.jsonl").open("x") as records,
        (out / "trials.jsonl").open("x") as results,
    ):
        with worker(out, signer, "publisher") as agent:
            for n, (key, i, s) in enumerate(fixtures()):
                if n >= limit:
                    break
                home = out / key
                row = provision(home, i, s)
                for plan in plans(n):
                    run_one(out, home, row, plan, agent, signer, records, results)
                print(key, "complete", flush=True)
        for n, (key, _, _) in enumerate(fixtures()):
            if n >= min(limit, 8):
                break
            home = out / key
            row = json.loads((home / "anchor.json").read_text())
            for phase in ("first", "sealed", "done"):
                label = f"exit_{n}_{phase}"
                with worker(out, signer, label) as agent:
                    plan = ("exit", "full", "none", "none", "exit_" + phase)
                    run_one(
                        out, home, row, plan, agent, signer, records, results, label
                    )


if __name__ == "__main__":
    collect(Path(sys.argv[1]).resolve())
