"""Synthetic research reducer. Channel assignments and completion heads are external."""

from dataclasses import dataclass

from evaluation.review_capture import Snapshot, OPEN
from evaluation.decoder_study import LABELS, digest


@dataclass(frozen=True)
class Event:
    scope: str
    lane: str
    value: str


def scope(s: Snapshot):
    return digest([s.case, s.revision, sorted(s.references())])


def complete(events):
    """Trusted producer's exact event set, independent of delivery order and retries."""
    return digest(sorted({(e.scope, e.lane, e.value) for e in events}))


def decide(s: Snapshot, events, head):
    key = scope(s)
    seen = set(events)
    if s.withdrawn or Event(key, "participation", "withdraw") in seen:
        return "withdrawn"
    if Event(key, "participation", "decline") in seen:
        return "decline"
    if head is None or any(e.scope != key for e in seen) or complete(seen) != head:
        return OPEN
    if Event(key, "participation", "grant") not in seen or len(seen) != 2:
        return OPEN
    other = next((e for e in seen if e.lane != "participation"), None)
    if other is None:
        return OPEN
    if s.options:
        refs = s.references()
        if other.lane != "selection" or len(refs) != len(s.options):
            return OPEN
        value = refs.get(other.value)
    else:
        if other.lane != "verdict":
            return OPEN
        value = other.value
    return value if value in LABELS[:3] else OPEN
