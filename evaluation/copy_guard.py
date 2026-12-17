"""Local Suite 13 publisher. The copying handle itself owns both protections."""

from contextlib import closing
from hashlib import sha256
from pathlib import Path
from secrets import token_hex
import sqlite3

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from evaluation import commit_recovery as rec, write_history_study as prior
from evaluation.commit_recovery_study import record
from evaluation.evidence import require
from evaluation.write_history import canonical

DOMAIN = "METTLE:copy:v1"


def sign(sk, kind, body):
    data = [DOMAIN, kind, body]
    return [data, sk.sign(canonical(data)).hex()]


def verify(pk, kind, packet):
    try:
        data, sig = packet
        pk.verify(bytes.fromhex(sig), canonical(data))
        if data[:2] == [DOMAIN, kind] and len(data) == 3:
            return data[2]
    except (TypeError, ValueError, InvalidSignature):
        pass
    return None


def attribute(actor, peer, local, witness, offered):
    """Two retained openings, never the receipt itself, supply the expected identity."""
    a = verify(actor, "opening", local)
    b = verify(peer, "witness", witness)
    r = verify(actor, "outcome", offered)
    if (
        a
        and a == b
        and r
        and len(r) == 2
        and r[0] == a
        and r[1] in ("cancelled", "committed")
    ):
        return r[1]
    return "unknown"


def connect(path, timeout=0):
    db = sqlite3.connect(path, timeout=timeout, isolation_level=None)
    prior.setup(db)
    return db


def read(db):
    return [
        db.execute("SELECT nonce FROM stamp").fetchone()[0],
        *[
            list(map(list, db.execute(f"SELECT * FROM {table} ORDER BY edge")))
            for table in ("effects", "events")
        ],
    ]


def opening(row, challenge, baseline, image):
    d = rec.original(row)
    return [
        list(d.action),
        d.attempt,
        challenge,
        image[0],
        baseline,
        sha256(canonical(image)).hexdigest(),
    ]


def vote(path, nonce, choice, barrier=None):
    """A single durable race winner. 'finish' permits one last step, not a success claim."""
    require(choice in ("finish", "cancel"))
    with closing(connect(path, timeout=10)) as db:
        if barrier is not None:
            barrier.wait(timeout=15)
        db.execute(
            "INSERT INTO votes VALUES(?,?) ON CONFLICT DO NOTHING", (nonce, choice)
        )
        return db.execute(
            "SELECT choice FROM votes WHERE nonce=?", (nonce,)
        ).fetchone()[0]


def decision(path, nonce):
    with closing(connect(path, timeout=10)) as db:
        got = db.execute("SELECT choice FROM votes WHERE nonce=?", (nonce,)).fetchone()
        return got[0] if got else None


class Abandon(Exception):
    pass


def publish(pipe, job, sk, public, local, barrier):
    """Publish on one enrolled connection; no active destination handle use in callbacks."""
    p = Path(job["path"])
    mode, cut = job["mode"], job["cut"]
    nonce = token_hex(24)
    votes = p / "ballot.sqlite"
    with (
        closing(connect(p / "source.sqlite")) as src,
        closing(connect(p / "receiver.sqlite")) as dst,
    ):
        src.execute("UPDATE stamp SET nonce=?", (nonce,))
        src.execute("ATTACH DATABASE ? AS guard", (str(p / "gate.sqlite"),))
        # The reserve-only arm reads before its transaction deliberately.
        if mode == "reserve":
            view = read(src)
        src.execute("BEGIN")
        if mode != "snapshot":
            require(
                src.execute("UPDATE guard.claim SET holder=?", (nonce,)).rowcount == 1
            )
        if mode != "reserve":
            view = read(src)
        binding = opening(job["row"], job["challenge"], job["base"], view)
        registered = sign(sk, "opening", binding)
        record(local, registered)
        pipe.send(("open", registered))
        allowed = verify(public, "witness", pipe.recv()) == binding
        if mode == "early":
            src.rollback()
        steps = []
        seen = set()

        def pause(phase):
            if phase in seen:
                return
            seen.add(phase)
            pipe.send(("phase", phase, src.in_transaction))
            require(pipe.recv() == "go")
            if cut == "exit_" + phase:
                raise SystemExit(0)
            if cut == "stop_" + phase:
                raise Abandon("interrupted")
            if phase in ("ready", "first") and decision(votes, nonce) == "cancel":
                raise Abandon("cancelled")

        def callback(status, left, total):
            steps.append([status, left, total])
            require(status in (sqlite3.SQLITE_OK, sqlite3.SQLITE_DONE) and total >= 4)
            if left == total - 1:
                pause("first")
            if left == 1 and "last" not in seen:
                pause("last")
                contested = barrier if cut.startswith("race") else None
                if vote(votes, nonce, "finish", contested) == "cancel":
                    raise Abandon("cancelled")
                pause("sealed")
            if status == sqlite3.SQLITE_DONE:
                require(left == 0 and "sealed" in seen)
                pause("done")

        status = "withheld"
        if allowed:
            try:
                pause("ready")
                src.backup(dst, pages=1, progress=callback, sleep=0)
                pause("returned")
                status = "committed"
            except Abandon as exc:
                status = str(exc)
        receipt = None
        if status in ("committed", "cancelled"):
            receipt = sign(sk, "outcome", [binding, status])
            record(local, receipt)
        pipe.send(
            (
                "end",
                status,
                steps,
                None if cut == "lose_ack" else receipt,
                src.in_transaction,
            )
        )
        require(pipe.recv() == "release")
        src.rollback()
    pipe.send(("closed",))


def publisher(pipe, witness_key, log, barrier):
    sk = Ed25519PrivateKey.generate()
    peer = Ed25519PublicKey.from_public_bytes(witness_key)
    with pipe, log.open("x") as local:
        pipe.send(sk.public_key().public_bytes_raw())
        while True:
            try:
                job = pipe.recv()
            except EOFError:
                return
            if job is None:
                return
            publish(pipe, job, sk, peer, local, barrier)
