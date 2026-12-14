"""Offline structured reviewer capture. Current receipt and catalogue are trusted inputs."""

from dataclasses import dataclass
from hashlib import sha256
import json

from evaluation.decoder_study import LABELS, digest
from evaluation.evidence import unique

OPEN = "unresolved"


@dataclass(frozen=True)
class Snapshot:
    case: str
    revision: int
    options: tuple[tuple[str, str], ...]  # statement, declared meaning
    withdrawn: bool = False

    def references(self):
        return {
            digest([self.case, self.revision, text, meaning]): meaning
            for text, meaning in self.options
        }


def receipt(raw):
    return sha256(raw.encode()).hexdigest()


def resolve(raw, head, current):
    """Read one JSON event against its separately retained head and live snapshot."""
    if type(raw) is not str or receipt(raw) != head:
        return OPEN
    try:
        event = json.loads(raw, object_pairs_hook=unique)
    except (ValueError, RecursionError):
        return OPEN
    if type(event) is not dict or set(event) != {
        "case",
        "revision",
        "participation",
        "verdict",
        "reference",
        "original",
    }:
        return OPEN
    if (
        event["case"] != current.case
        or type(event["revision"]) is not int
        or event["revision"] != current.revision
        or digest(event["original"]) != current.case
    ):
        return OPEN
    state, verdict, ref = (event[k] for k in ("participation", "verdict", "reference"))
    if current.withdrawn or state == "withdraw":
        if (
            current.withdrawn
            and state == "withdraw"
            and verdict is None
            and ref is None
        ):
            return "withdrawn"
        return OPEN
    if state == "decline" and verdict is None:
        decision = "decline"
    elif state == "participate" and verdict in LABELS[:3]:
        decision = verdict
    else:
        return OPEN
    if current.options:
        options = current.references()
        if (
            len(options) != len(current.options)
            or type(ref) is not str
            or options.get(ref) != decision
        ):
            return OPEN
    elif ref is not None:
        return OPEN
    return decision
