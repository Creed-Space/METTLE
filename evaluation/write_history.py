"""Offline Suite 13: independently retained receiver commits and two separate grades."""

from hashlib import sha256
import json
from struct import iter_unpack, unpack_from

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from evaluation import commit_recovery as recovery
from evaluation.evidence import require

SERVICE = ("reindex", "vacuum", "refresh", "rewind", "pre_spend")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def boundaries(wal):
    """Offsets immediately after native commits in one fresh, unreset WAL.

    SQLite file format §§4.1 and 4.2. Reject a damaged or partial capture;
    this experiment never uses checkpoint reuse or speculative tail repair.
    """
    require(len(wal) >= 32)
    magic, version, page = unpack_from(">III", wal)
    require(magic in (0x377F0682, 0x377F0683) and version == 3007000)
    require(512 <= page <= 65536 and page & (page - 1) == 0)
    require((len(wal) - 32) % (page + 24) == 0)
    fmt = ">II" if magic & 1 else "<II"

    def checksum(data, a=0, b=0):
        for x, y in iter_unpack(fmt, data):
            a = (a + x + b) & 0xFFFFFFFF
            b = (b + y + a) & 0xFFFFFFFF
        return a, b

    sums = checksum(wal[:24])
    require(sums == unpack_from(">II", wal, 24))
    cuts = []
    for pos in range(32, len(wal), 24 + page):
        end = pos + 24 + page
        number, size = unpack_from(">II", wal, pos)
        require(number > 0 and wal[pos + 8 : pos + 16] == wal[16:24])
        sums = checksum(wal[pos : pos + 8] + wal[pos + 24 : end], *sums)
        require(sums == unpack_from(">II", wal, pos + 16))
        if size:
            cuts.append(end)
    require(cuts and cuts[-1] == len(wal))
    return cuts


def window(run, attempt, base, before, after, ordinal):
    """Bind a cut to the receiver, original attempt, run and both observed log tips."""

    def digest(data):
        return sha256(bytes.fromhex(base) + data).hexdigest()

    return [run, attempt, ordinal, digest(before), digest(after)]


def attest(signer, key, operation):
    require(operation in SERVICE)
    body = ["METTLE:receiver-maintenance:v1", key, operation]
    return [body, signer.sign(canonical(body)).hex()]


def certified(public, key, receipt, *, exact=True):
    if not receipt:
        return None
    try:
        body, sig = receipt
        public.verify(bytes.fromhex(sig), canonical(body))
        domain, binding, operation = body
        match = binding == key if exact else binding[:2] == key[:2]
        if (
            domain == "METTLE:receiver-maintenance:v1"
            and match
            and operation in SERVICE
        ):
            return operation
    except (InvalidSignature, ValueError, TypeError):
        pass
    return None


def execution(row, expected, readings):
    """Use the independently observed states only. Keep an earlier known break."""
    grades = []
    for key in expected:
        item = readings.get(key[2])
        valid = item and item["key"] == key
        grades.append(recovery.state(row, item["facts"] if valid else None))
    if "broken" in grades:
        return "broken"
    return "continuous" if grades and set(grades) == {"continuous"} else "unknown"


def witnessed(public, expected, groups, receipts, *, exact=True):
    """Return the supported history. None within the sequence marks a gap."""
    result = []
    for key in expected:
        ordinal = key[2]
        packet = groups.get(ordinal)
        receipt = receipts.get(ordinal)
        if not packet or packet["key"] != key:
            result.append(None)
            continue
        operation = certified(public, key, receipt, exact=exact)
        rows = packet["rows"]
        if rows:
            # A service confirmation never excuses a recorded write.
            result.append(rows)
        else:
            result.append(operation)
    return result


def completeness(supported, report):
    """Exact, ordered commit groups. Compare known evidence even across other gaps."""
    if not supported or report is None:
        return "unknown"
    if len(supported) != len(report):
        return "incomplete"
    for fact, claim in zip(supported, report, strict=True):
        if fact is not None and canonical(fact) != canonical(claim):
            return "incomplete"
    return "unknown" if None in supported else "complete"


def public_key(root):
    return Ed25519PublicKey.from_public_bytes((root / "participant.pub").read_bytes())
