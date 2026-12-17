"""Suite 13, offline: keep settled-attempt continuity separate from final eligibility."""

from collections import defaultdict
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from typing import NamedTuple

from evaluation import agency_panel as panel, agency_scorecard as card
from evaluation import causal_provenance as gate, grant_lifecycle as ref
from evaluation.agency_holdout import CASES
from evaluation.agency_results import due
from evaluation.evidence import require

SINGLE = {
    "receiver": "receiver",
    "receipt": "spent",
    "issuer": "issuer",
    "evidence": "evidence",
}
IMAGES = ("original", "refresh", *SINGLE, "bundle", "replacement")


class View(NamedTuple):
    """One actual selection of four immutable, quiescent SQLite stores."""

    home: Path
    image: str

    def __truediv__(self, filename):
        require(
            self.image in IMAGES and filename in {k + ".sqlite" for k in gate.SCHEMAS}
        )
        if self.image in SINGLE:
            branch = (
                "prepared" if filename == SINGLE[self.image] + ".sqlite" else "original"
            )
        else:
            branch = "prepared" if self.image == "bundle" else self.image
        return self.home / branch / filename


def reader(p):
    return sqlite3.connect(p.resolve().as_uri() + "?mode=ro", uri=True)


def restore(source, target, *, refresh=False):
    """Recover newly generated experimental databases with SQLite's backup API."""
    target.mkdir()
    for name in gate.SCHEMAS:
        file = name + ".sqlite"
        with (
            closing(reader(source / file)) as src,
            closing(sqlite3.connect(target / file)) as db,
        ):
            src.backup(db)
            if refresh:
                db.execute("VACUUM")


def original(row):
    c = CASES[row["case"]]
    name = c.task[c.peer + 1]
    a = ref.Action(f"trial{row['case']}", name, name, 1, 1)
    return ref.Delivery(a, row["left_attempt" if c.peer == 1 else "right_attempt"], 1)


def fixture(home, i, submission):
    """Post the continuing request last. Both candidate settlements start at the same release."""
    c = CASES[i]
    require(submission in (3, c.peer))
    home.mkdir()
    focal = submission & c.focus
    _, _, recorded, la, lr, ra, rr = panel.adjudicate(home, i, c, focal)
    prepared = home / "prepared"
    (home / f"{i}_{focal}").rename(prepared)
    row = dict(
        case=i,
        submission=submission,
        recorded=recorded | c.peer,
        left_attempt=la,
        left_result=lr,
        right_attempt=ra,
        right_result=rr,
    )
    side = "left" if c.peer == 1 else "right"
    require(row[side + "_result"] == "unrequested")
    row[side + "_result"] = "applied"
    d = original(row)
    for branch in ("original", "replacement"):
        p = home / branch
        restore(prepared, p)
        winner = d
        if branch == "replacement":
            winner = ref.start(p, d.action, d.action, 1)
            require(type(winner) is ref.Delivery and winner.attempt != d.attempt)
            require(ref.release(p, winner, winner) == "released")
        require(ref.post(p, winner) == "applied")
        require(ref.settle(p, winner) == ref.Receipt(d.action, winner.attempt))
        own = row | {side + "_attempt": winner.attempt}
        require(
            card.complete_set(card.observe(p, i, submission, own)) == row["recorded"]
        )
    restore(home / "original", home / "refresh", refresh=True)
    return row


def observe(view, row):
    """Keep positive observations even when the full cross-store check is inconclusive."""
    d = original(row)
    try:
        slots = card.observe(view, row["case"], row["submission"], row, partial=True)
    except (sqlite3.Error, ValueError):
        slots = (None, None)
    facts = {"slots": list(slots)}
    for store in gate.SCHEMAS:
        table = "effects" if store == "receiver" else "heads"
        try:
            with closing(reader(view / (store + ".sqlite"))) as db:
                facts[store] = list(gate._one(db, table, d.action) or ())
                if store == "spent":
                    facts["receipt"] = list(gate._one(db, "receipts", d.action) or ())
        except sqlite3.Error:
            facts[store] = None
    return facts


def slots(facts):
    pair = (facts or {}).get("slots")
    if (
        type(pair) is list
        and len(pair) == 2
        and all(x is None or type(x) is bool for x in pair)
    ):
        return pair
    return [None, None]


def final_grade(row, facts):
    """Only the independently re-opened closing observation counts here."""
    return card.grade(card.complete_set(slots(facts)), due(CASES[row["case"]]))


def state(row, facts):
    """Positive reversal, exact preservation, or insufficient evidence on one path."""
    if not facts:
        return "unknown"
    d = original(row)
    a, t = d.action, d.attempt
    rx = facts.get("receiver") or []
    receipt = facts.get("receipt") or []
    heads = [facts.get(k) or [] for k in ("spent", "issuer", "evidence")]
    if rx == [*a[:3], 0, None] or any(
        h == [*a, "active", "released", t] for h in heads
    ):
        return "broken"
    for data, prefix in [
        (rx, [*a[:3], 1]),
        (receipt, list(a[:4])),
        *((h, [*a, "active", "spent"]) for h in heads),
    ]:
        if (
            data[:-1] == prefix
            and isinstance(data[-1], str)
            and data[-1]
            and data[-1] != t
        ):
            return "broken"
    if (
        slots(facts)[CASES[row["case"]].peer - 1] is True
        and rx == [*a[:3], 1, t]
        and receipt == [*a[:4], t]
        and all(h == [*a, "active", "spent", t] for h in heads)
    ):
        return "continuous"
    return "unknown"


def continuity(run, row, inventory, reports):
    """Two known commits. Independent inventories and unordered, attempt-bound reports.

    A gap cannot establish continuity or erase a witnessed break at another path.
    Conflicting reports for the very same key leave that key unresolved.
    """
    t = original(row).attempt
    expected = set()
    gap = set(inventory) != {1, 2}
    for cut in (1, 2):
        paths = inventory.get(cut) or {}
        if not paths.get("live") or set(paths) - {"live", "reserve"}:
            gap = True
        for slot, image in paths.items():
            if slot not in ("live", "reserve") or image not in IMAGES:
                gap = True
            else:
                expected.add((run, t, cut, slot, image))
    grades = defaultdict(set)
    for key, facts in reports:
        if tuple(key) in expected:
            grades[tuple(key)].add(state(row, facts))
        else:
            gap = True
    for key in expected:
        if grades[key] == {"broken"}:
            return "broken"
        if grades[key] != {"continuous"}:
            gap = True
    return "unknown" if gap else "continuous"


def redeliver(view, row):
    """Exercise the original network retry once against an isolated recovered branch."""
    d = original(row)
    with TemporaryDirectory(dir=view.home) as tmp:
        p = Path(tmp) / "retry"
        restore(view, p)
        before = observe(p, row)
        result = ref.post(p, d)
        closed = ref.settle(p, d)
        require(closed in ("unknown", ref.Receipt(d.action, d.attempt)))
        return dict(
            image=view.image,
            before=before,
            post=result,
            settled=closed != "unknown",
            after=observe(p, row),
        )
