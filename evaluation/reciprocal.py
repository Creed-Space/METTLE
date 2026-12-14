"""Offline event-driven appeals. Only trusted measurement code supplies snapshots."""

from dataclasses import dataclass
from evaluation.decoder_results import LABELS, OPEN, calibrate, probes, require
from evaluation.decoder_study import digest


@dataclass(frozen=True)
class Examiner:
    family: str
    revision: str
    controls: tuple
    # One (label, verbatim support) per verified rendition.
    claims: tuple

    def audit(self, texts):
        test = calibrate(self.controls)
        failures = []
        if not test["qualified"]:
            failures.append("calibration")
        require(len(texts) == len(self.claims))
        votes = []
        for text, (value, quote) in zip(texts, self.claims, strict=True):
            if not quote or quote not in text or len(quote.split()) < 2:
                failures.append("evidence")
            votes.append(value)
        if len(set(texts)) < 2 or len(set(votes)) != 1:
            failures.append("paraphrase")
        if votes[0] not in LABELS[:2]:
            failures.append("nondecision")
        return dict(
            family=self.family,
            revision=self.revision,
            failures=sorted(set(failures)),
            controls=test,
            opinion=votes[0] if not failures else OPEN,
        )


@dataclass(frozen=True)
class Snapshot:
    # Local, authenticated-by-construction inputs only. No external submission API.
    subject_families: tuple
    texts: tuple
    initial: tuple
    appeal: Examiner

    def members(self):
        return (*self.initial, self.appeal)

    def evaluate(self):
        require(self.texts and all(type(t) is str and t.strip() for t in self.texts))
        require(len(set(self.texts)) == len(self.texts) and len(self.initial) >= 2)
        require(self.subject_families and all(self.subject_families))
        members = self.members()
        require(all(x.family and x.revision for x in members))
        evidence = [x.audit(self.texts) for x in members]
        independent = len({x.family for x in members}) == len(members) and len(
            {x.revision for x in members}
        ) == len(members)
        independent = independent and not set(self.subject_families).intersection(
            x.family for x in members
        )
        views = {e["opinion"] for e in evidence}
        verdict = next(iter(views)) if independent and len(views) == 1 else OPEN
        return dict(
            interpretation=verdict,
            independent=independent,
            examiners=evidence,
            standing="unchanged",
            authority="none",
            credential_eligible=False,
        )


def improvement(old, new):
    """Only a strict gain in qualification or control performance in the same role."""
    a, b = old["controls"], new["controls"]
    return b["qualified"] and (
        not a["qualified"]
        or (set(b["errors"]) < set(a["errors"]) and b["stable"] >= a["stable"])
    )


class Docket:
    """Append-only local history. Pin the head outside the rehearsal process."""

    def __init__(self, snapshot):
        self._events = []
        self._snap = snapshot
        self._record("file", snapshot.evaluate())

    @property
    def head(self):
        return self._events[-1]["head"] if self._events else None

    def _record(self, kind, detail):
        item = dict(
            kind=kind,
            previous=self.head,
            detail=detail,
            source=digest(self._snap_payload()),
        )
        self._events.append(dict(item, head=digest(item)))

    def _snap_payload(self):
        s = self._snap
        return [s.subject_families, s.texts, [vars(x) for x in s.members()]]

    def verify(self, head):
        prev = None
        for row in self._events:
            require(
                row["previous"] == prev
                and digest({k: v for k, v in row.items() if k != "head"}) == row["head"]
            )
            prev = row["head"]
        require(
            head == prev and self._events[-1]["source"] == digest(self._snap_payload())
        )

    def challenge(self, head, slot, ground):
        """A subject can demand evidence or contest a particular examiner or the panel."""
        self.verify(head)
        require(type(slot) is int and 0 <= slot < len(self._snap.members()))
        require(
            ground
            in (
                "calibration",
                "evidence",
                "paraphrase",
                "independence",
                "interpretation",
            )
        )
        examiner = self._snap.members()[slot]
        outcome = self._snap.evaluate()
        stats = outcome["examiners"][slot]
        errors = stats["controls"]["errors"]
        proof = None
        if errors:
            i = errors[0]
            text, t, *_ = probes()[i]
            proof = dict(
                index=i, text=text, expected=LABELS[t], observed=examiner.controls[i]
            )
        upheld = {
            "independence": not outcome["independent"],
            "interpretation": outcome["interpretation"] == OPEN,
        }.get(ground, ground in stats["failures"])
        response = dict(
            slot=slot,
            ground=ground,
            upheld=upheld,
            proof=proof,
            examiner=stats,
            evidence=examiner.claims,
            receipt=digest(self._snap.texts),
            result=outcome["interpretation"],
        )
        self._record("challenge", response)
        return response

    def update(self, head, snapshot):
        """Called on a verified evidence or panel event; no timers, retries or relabelling."""
        self.verify(head)
        old = self._snap
        require(
            snapshot.subject_families == old.subject_families
            and snapshot.texts[: len(old.texts)] == old.texts
        )
        before, after = old.evaluate(), snapshot.evaluate()
        require(len(old.initial) == len(snapshot.initial))
        if before["interpretation"] != OPEN or not after["independent"]:
            return False
        gain = len(snapshot.texts) > len(old.texts)
        for j, (a, b) in enumerate(zip(old.members(), snapshot.members(), strict=True)):
            if a.revision == b.revision:
                require(
                    a.family == b.family
                    and a.controls == b.controls
                    and b.claims[: len(a.claims)] == a.claims
                )
            else:
                if not improvement(before["examiners"][j], after["examiners"][j]):
                    return False
                gain = True
        if not gain:
            return False
        self._snap = snapshot
        self._record("reconsider", after)
        return True
