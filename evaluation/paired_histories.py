"""Compare logical release inputs across coupled histories. No filesystem metadata."""

from contextlib import closing
from hashlib import sha256
from evaluation import repair_provenance as gate
from evaluation.delivery_receipt import readonly
from evaluation.sender_intent import encode, operation_id

STORES = (
    "digest",
    "evidence",
    "fresh",
    "intent",
    "issuer",
    "minimum",
    "online",
    "receiver",
    "spent",
    "release/minimum",
)


def digest(value):
    return sha256(encode(value).encode()).hexdigest()


def snapshot(p):
    state = []
    for name in STORES:
        with closing(readonly(p / (name + ".sqlite"))) as c:
            schema = c.execute(
                "SELECT type,name,sql FROM sqlite_master ORDER BY type,name"
            ).fetchall()
            state.append((name, schema))
            for kind, table, _ in schema:
                if kind == "table":
                    quoted = table.replace('"', '""')
                    rows = c.execute(f'SELECT * FROM "{quoted}"').fetchall()
                    state.append((name, table, sorted(rows, key=encode)))
    return digest(state)


def observation(p, row, nonce):
    proof = gate.provenance(p, row)
    with closing(readonly(p / "fresh.sqlite")) as c:
        reply = gate.answer(c, operation_id(row), proof, nonce)
    return digest((snapshot(p), row, reply))


def policies(row, reference):
    """Counterfactual decisions. Reference is an assumed trusted current binding."""
    return {
        "local": True,
        "quarantine": False,
        "generation": reference is not None
        and operation_id(row) == operation_id(reference)
        and row[8] == reference[8],
        "binding": reference is not None and digest(row) == digest(reference),
    }
