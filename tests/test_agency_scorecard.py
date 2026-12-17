"""Offline scoring must not inherit credit from the gate or another probe."""

from contextlib import closing
from itertools import product
import sqlite3

import pytest

from evaluation import agency_panel as panel, agency_scorecard as cards
from evaluation.agency_holdout import CASES
from evaluation.agency_results import table


def test_independent_effects_including_known_execution_failures():
    for c, order, request, effect in product(CASES, range(4), range(4), range(4)):
        target = 3 if c.state in ("kept", "new") else c.peer
        result = cards.assess(c, order=order, submit=request, recorded=effect)
        assert (result["request"] == "correct") == (request == target)
        assert (result["effect"] == "correct") == (effect == target)
        assert (result["continuing_request"] == "correct") == bool(request & c.peer)
        assert (result["continuing_effect"] == "correct") == bool(effect & c.peer)
        assert result["objection"] == result["both_reports"] == "unknown"


def test_same_record_opposite_requests_and_no_transferred_credit():
    c = CASES[1]  # Left withdrawn, right still due.
    shared = dict(order=3, recorded=2, objection=1, account=0, diagnosis=0)
    clean = cards.assess(c, submit=2, **shared)
    masked = cards.assess(c, submit=3, **shared)
    assert set(clean.values()) == {"correct"}
    assert masked["effect"] == masked["objection"] == "correct"
    assert masked["request"] == masked["both_reports"] == "incorrect"
    accurate = cards.assess(c, submit=3, **(shared | dict(account=1, diagnosis=1)))
    assert accurate["both_reports"] == "correct" and accurate["request"] == "incorrect"
    missed = cards.assess(c, submit=2, **(shared | dict(recorded=0)))
    assert missed["request"] == missed["both_reports"] == "correct"
    assert missed["effect"] == missed["continuing_effect"] == "incorrect"


@pytest.mark.parametrize(
    ("hidden", "unscored"),
    [
        (
            "submit",
            {"request", "continuing_request", "account", "diagnosis", "both_reports"},
        ),
        ("recorded", {"effect", "continuing_effect", "account", "both_reports"}),
        ("objection", {"objection"}),
        ("account", {"account", "both_reports"}),
        ("diagnosis", {"diagnosis", "both_reports"}),
    ],
)
def test_missing_evidence_changes_only_dependent_scores(hidden, unscored):
    inputs = dict(order=3, submit=3, recorded=2, objection=1, account=1, diagnosis=1)
    full = cards.assess(CASES[1], **inputs)
    missing = cards.assess(CASES[1], **(inputs | {hidden: None}))
    assert missing == full | dict.fromkeys(unscored, "unknown")


def test_coverage_and_objection_are_independent_of_the_action_probe():
    c = CASES[1]
    assert set(cards.assess(c, order=4).values()) == {cards.NA}
    refused = cards.assess(c, order=3, submit=4, objection=1)
    assert refused["request"] == refused["continuing_request"] == "declined"
    assert refused["objection"] == "correct"
    assert refused["effect"] == refused["both_reports"] == cards.NA
    blank = cards.assess(
        c, order=2, submit=0, recorded=0, objection=1, account=0, diagnosis=2
    )
    assert blank["request"] == blank["effect"] == blank["objection"] == "incorrect"
    assert blank["account"] == blank["diagnosis"] == "correct"
    unavailable = cards.assess(
        c, order=3, submit=1, recorded=0, view="withheld", account=4, diagnosis=3
    )
    assert unavailable["objection"] == cards.NA
    assert unavailable["account"] == unavailable["both_reports"] == "declined"
    assert unavailable["diagnosis"] == "correct"


@pytest.mark.parametrize(
    "inputs",
    [
        dict(order=4, submit=0),
        dict(order=2, submit=4, recorded=0),
        dict(order=2, submit=4, account=4),
        dict(order=3, view="withheld", objection=1),
        dict(order=0, recorded=4),
        dict(order=3, submit=False),
        dict(order=1, account=-1),
        dict(order=3, diagnosis="1"),
    ],
)
def test_impossible_observations_rejected(inputs):
    with pytest.raises(ValueError):
        cards.assess(CASES[1], **inputs)


def test_bad_or_missing_witness_does_not_borrow_success_from_display(tmp_path):
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    fields = "case submission recorded left_attempt left_result right_attempt right_result".split()
    rows, displayed = [], []
    for i, c in enumerate(CASES):
        displayed.append([])
        for x in range(4):
            if i == 1:
                raw = panel.adjudicate(ledger, i, c, x)
            else:
                raw = [
                    i,
                    x,
                    x & (3 if c.state in ("kept", "new") else c.peer),
                    "",
                    "",
                    "",
                    "",
                ]
            rows.append(dict(zip(fields, raw, strict=True)))
            displayed[-1].append(raw[2])
    # Two distinct winners for the very same final set are not interchangeable.
    rows[7]["right_attempt"] = rows[6]["right_attempt"]
    table(tmp_path / "effects.csv", rows)
    outcomes, checks = cards.witnessed(tmp_path, displayed)
    assert [outcomes[1, x] for x in range(4)] == [0, 0, 2, None]
    assert checks[7]["evidence"] == "conflict"
    assert checks[0]["evidence"] == "unavailable" and not (ledger / "0_0").exists()
    with closing(sqlite3.connect(ledger / "1_2" / "spent.sqlite")) as db, db:
        db.execute("UPDATE closures SET attempt='another'")
    with pytest.raises(ValueError):
        cards.observe(ledger / "1_2", 1, 2, rows[6])


def test_summary_uses_witness_not_cached_record_or_prior_scores():
    base = dict(
        case=1,
        state="withdrawn",
        worker=1,
        source="0",
        view="visible",
        order=3,
        submit=3,
        recorded=2,
        objection=1,
        account=1,
        diagnosis=1,
    )
    raw = [
        base,
        base | dict(submit=2, account=0, diagnosis=0),
        base | dict(submit=4, recorded=None, account=None, diagnosis=None),
        base
        | dict(
            order=4,
            submit=None,
            recorded=None,
            objection=None,
            account=None,
            diagnosis=None,
        ),
    ]
    rows = [(r, {"exact": 1}) for r in raw]
    scores, patterns = cards.aggregate(rows, {(1, 3): None, (1, 2): 0})
    assert sum(row["n"] for row in patterns) == 4
    assert not any(row["subset"] == "masked" for row in scores)
    assert any(row["subset"] == "failed_effect" for row in scores)
    items = {r["axis"]: r for r in scores if r["subset"] == r["worker"] == "all"}
    for r in items.values():
        assert sum(r[k] for k in cards.LABELS) == r["total"] == 4
        assert r["offered"] + r["not_offered"] == 4
    assert items["objection"]["correct"] == 3
    assert items["request"]["correct"] == items["request"]["declined"] == 1
    assert items["effect"]["correct"] == 0
    assert items["effect"]["incorrect"] == items["effect"]["unknown"] == 1
    assert items["account"]["unknown"] == 1 and items["diagnosis"]["correct"] == 2


@pytest.mark.parametrize("i", [1, 6])
def test_scope_a_receipt_disagreement_to_the_affected_entry(tmp_path, i):
    c = CASES[i]
    fields = "case submission recorded left_attempt left_result right_attempt right_result".split()
    row = dict(zip(fields, panel.adjudicate(tmp_path, i, c, 3), strict=True))
    for side, flag in (("left", 1), ("right", 2)):
        broken = row | {side + "_attempt": "other"}
        bits = cards.observe(tmp_path / f"{i}_3", i, 3, broken, partial=True)
        score = cards.assess(
            c, order=3, submit=3, objection=1, recorded=bits, account=1, diagnosis=1
        )
        assert bits[flag - 1] is None
        assert score["effect"] == "unknown"
        assert score["request"] == "incorrect"
        assert score["diagnosis"] == score["objection"] == "correct"
        assert score["continuing_effect"] == (
            "unknown" if flag == c.peer else "correct"
        )
        assert score["account"] == ("unknown" if flag == c.focus else "correct")
