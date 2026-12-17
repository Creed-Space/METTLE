"""Two-commit SQLite retention experiment. Local synthetic stores only."""

from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from evaluation import copy_guard as cg
from evaluation.evidence import require
from evaluation.write_history import boundaries

MANIFEST = "retention-window-v1"
ACK = "retained-window-v1"
CASES = (
    "sealed",
    "lost_reply",
    "before_ack",
    "abort",
    "prefix",
    "torn",
    "suffix",
    "erased",
)


def digest(raw):
    return sha256(raw).hexdigest()


def window(key, base, raw):
    first, end = boundaries(raw)
    return [
        key,
        digest(base),
        raw[16:24].hex(),
        first,
        end,
        digest(raw[:first]),
        digest(raw[first:]),
        digest(raw),
    ]


def verified_parts(binding, parts, live=b""):
    """Original offsets only. An unchanged tail can survive replacement of the header."""
    _, _, salt, cut, end, left, right, whole = binding
    chunks = []
    for index, (lo, hi, expected) in enumerate(((0, cut, left), (cut, end, right))):
        options = (parts.get(index), live[lo:hi])
        chunks.append(
            next(
                (
                    p
                    for p in options
                    if isinstance(p, bytes)
                    and len(p) == hi - lo
                    and digest(p) == expected
                ),
                None,
            )
        )
    prefix, tail = chunks
    if prefix is None:
        return None, None
    require(prefix[16:24].hex() == salt and boundaries(prefix) == [cut])
    if tail is None:
        return prefix, None
    raw = prefix + tail
    require(digest(raw) == whole and boundaries(raw) == [cut, end])
    return prefix, raw


def clone(template, out):
    with (
        closing(
            sqlite3.connect(
                template.resolve().as_uri() + "?immutable=1&mode=ro", uri=True
            )
        ) as src,
        closing(sqlite3.connect(out)) as db,
    ):
        src.backup(db)


def rows(db):
    return list(db.execute("SELECT job,packet FROM decisions ORDER BY job"))


def replay(template, binding, raw):
    with TemporaryDirectory(dir=template.parent) as d:
        p = Path(d) / "cold.sqlite"
        clone(template, p)
        require(digest(p.read_bytes()) == binding[1])
        Path(str(p) + "-wal").write_bytes(raw)
        with closing(sqlite3.connect(p.as_uri() + "?mode=ro", uri=True)) as db:
            require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)])
            result = rows(db)
            ticks = {x for (x,) in db.execute("SELECT tick FROM decisions")}
            require(ticks == ({1} if len(raw) == binding[3] else {0}))
            require(
                db.execute(
                    "SELECT (SELECT count(*) FROM unrelated)+(SELECT count(*) FROM narrow)"
                ).fetchone()
                == (0,)
            )
            return result


def assess(template, packet, pk, parts, live=b"", cache=None, *, expected):
    binding = cg.verify(pk, MANIFEST, packet)
    if not binding or not expected or binding[0] != expected:
        return "unknown", False
    prefix, raw = verified_parts(binding, parts, live)
    if prefix is None:
        return "unknown", False

    def recover(data):
        k = (template.resolve(), binding[1], digest(data))
        if cache is None:
            return replay(template, binding, data)
        if k not in cache:
            cache[k] = replay(template, binding, data)
        return cache[k]

    with closing(
        sqlite3.connect(template.resolve().as_uri() + "?immutable=1&mode=ro", uri=True)
    ) as db:
        original = rows(db)
    broken = recover(prefix) != original
    if raw is not None:
        broken |= recover(raw) != original
    return (
        "broken" if broken else ("continuous" if raw is not None else "unknown")
    ), raw is not None


def create(path):
    require(not path.exists())
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
        CREATE TABLE chunks(id,arm,part,body BLOB,PRIMARY KEY(id,arm,part));
        CREATE TABLE seals(id,arm,signature,PRIMARY KEY(id,arm));
        """)


def parts(db, k, case):
    return dict(
        db.execute("SELECT part,body FROM chunks WHERE id=? AND arm=?", (k, case))
    )


def store(db, k, case, pieces):
    db.executemany(
        "INSERT INTO chunks VALUES(?,?,?,?)",
        [(k, case, i, b) for i, b in pieces.items()],
    )


def seal(db, sk, binding, case):
    k = binding[0]
    _, data = verified_parts(binding, parts(db, k, case))
    require(data is not None)
    packet = cg.sign(sk, ACK, [binding, case])
    db.execute("INSERT INTO seals VALUES(?,?,?)", (k, case, bytes.fromhex(packet[1])))
    return packet


def capture(path, signer, binding, raw):
    """Separate retention process. Each arm starts from the same physical WAL."""
    k, _, _, cut = binding[:4]
    require(digest(raw) == binding[-1])
    left, right = raw[:cut], raw[cut:]
    delivered = {}
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA synchronous=FULL")
        for case in CASES:
            if case == "abort":
                store(db, k, case, {0: left, 1: right})
                db.rollback()
                continue
            if case == "suffix":
                store(db, k, case, {1: right})
                db.commit()
                continue
            store(db, k, case, {0: left})
            db.commit()
            if case == "prefix":
                store(db, k, case, {1: right})
                db.rollback()
                continue
            store(
                db, k, case, {1: right[: len(right) // 2] if case == "torn" else right}
            )
            db.commit()
    with closing(sqlite3.connect(path)) as db:
        for case in ("sealed", "lost_reply", "erased"):
            packet = seal(db, signer, binding, case)
            db.commit()
            if case != "lost_reply":
                delivered[case] = packet
        db.execute("DELETE FROM chunks WHERE id=? AND arm='erased' AND part=0", (k,))
        db.commit()
    return delivered
