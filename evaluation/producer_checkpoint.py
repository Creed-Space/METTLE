"""Machine-only checkpoint experiment. Trusted channel labels, fixed roster."""

from evaluation.decoder_study import digest

ROSTER = ("grant", "monitor", "observer")
SOURCE = """
CREATE TABLE events(batch TEXT, seq INTEGER, body TEXT, PRIMARY KEY(batch,seq));
CREATE TABLE closed(batch TEXT PRIMARY KEY, n INTEGER, head TEXT);
"""
SINK = """
CREATE TABLE received(batch TEXT, source TEXT, kind TEXT, seq INTEGER, body TEXT,
 PRIMARY KEY(batch,source,kind,seq,body));
CREATE TABLE effects(batch TEXT PRIMARY KEY, token TEXT);
CREATE TABLE audit(id INTEGER PRIMARY KEY,batch TEXT,source TEXT,kind TEXT,seq INTEGER,body TEXT,outcome TEXT);
"""


def checkpoint(batch, source, values):
    return source, "final", len(values), digest([batch, source, values])


def produce(db, batch, source, body=None):
    """Append or freeze an immutable local stream; a late write is explicitly rejected."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        end = db.execute("SELECT n,head FROM closed WHERE batch=?", (batch,)).fetchone()
        if end:
            if body is not None:
                raise ValueError("batch already closed")
            return source, "final", *end
        values = [
            r[0]
            for r in db.execute(
                "SELECT body FROM events WHERE batch=? ORDER BY seq", (batch,)
            )
        ]
        if body is not None:
            db.execute(
                "INSERT INTO events VALUES (?,?,?)", (batch, len(values) + 1, body)
            )
            return source, "event", len(values) + 1, body
        message = checkpoint(batch, source, values)
        db.execute("INSERT INTO closed VALUES (?,?,?)", (batch, *message[2:]))
        return message


def evaluate(batch, token, packets):
    streams = {s: [] for s in ROSTER}
    ends = {}
    for source, kind, n, body in set(packets):
        if source not in streams or type(n) is not int or type(body) is not str:
            return "conflict"
        if kind == "event" and n > 0:
            streams[source].append((n, body))
        elif kind == "final" and n >= 0 and source not in ends:
            ends[source] = (source, kind, n, body)
        else:
            return "conflict"
    if any(
        body in ("withdraw", "decline", "pending")
        for rows in streams.values()
        for _, body in rows
    ):
        return "veto"
    if len(ends) != len(ROSTER):
        return "waiting"
    for source, rows in streams.items():
        rows.sort()
        if len(rows) < ends[source][2]:
            return "waiting"
        if any(n != i for i, (n, _) in enumerate(rows, 1)):
            return "conflict"
        if checkpoint(batch, source, [v for _, v in rows]) != ends[source]:
            return "conflict"
    if streams["grant"] != [(1, token)] or any(
        v != "ready" for s in ROSTER[1:] for _, v in streams[s]
    ):
        return "conflict"
    return "ready"


def deliver(db, batch, token, message):
    """One transactional decision attempt after each delivery. No remote effects."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "INSERT OR IGNORE INTO received VALUES (?,?,?,?,?)", (batch, *message)
        )
        seen = db.execute(
            "SELECT source,kind,seq,body FROM received WHERE batch=?", (batch,)
        )
        result = evaluate(batch, token, seen)
        if result == "ready":
            cur = db.execute(
                "INSERT INTO effects VALUES (?,?) ON CONFLICT(batch) DO NOTHING",
                (batch, token),
            )
            result = "consumed" if cur.rowcount else "duplicate"
        db.execute(
            "INSERT INTO audit(batch,source,kind,seq,body,outcome) VALUES (?,?,?,?,?,?)",
            (batch, *message, result),
        )
        return result
