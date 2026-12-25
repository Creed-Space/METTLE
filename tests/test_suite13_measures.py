"""Machine-only history controls, independent of archived model outputs."""

from itertools import product
from typing import Any

import pytest

from evaluation.suite13_measures import ARMS, BITS, FORMS, digest, score


def panel():
    rows = []
    replies: dict[str, list[Any]] = {a: [] for a in ARMS}
    gold = dict(
        first="posted", mid="unknown", previous="posted", current="posted", changes="2"
    )
    options = {k: ["posted", "unknown", "blocked"] for k in gold}
    options["changes"] = list("012345")
    for f, o, t in product(FORMS, BITS, BITS):
        data: dict[str, Any] = dict(
            target=["j", 1],
            journal=[
                [1, "j", 1, "a", 1, "posted", 0],
                [1, "j", 2, "a", 1, "blocked", 1],
            ],
        )
        if f == "nested":
            data["notices"] = [[2, 2, 0], [4, 3, 2]]
        else:
            data["excluded"] = [[2, 0], [3, 0]]
        if o:
            data = {k: v if k == "target" else v[::-1] for k, v in data.items()}
        p = dict(stage="history", options=options, data=data)
        rows.append(
            [
                p,
                [0, f, o, t],
                gold,
                ["posted", "unknown", "unknown", "posted", "posted", "posted"],
            ]
        )
        for a in ARMS:
            wrong = f == "nested" and (o if a == "free" else t)
            r = dict(gold, changes="0") if wrong else gold
            replies[a].append([digest(p), "history", r, digest(r)])
    return rows, replies


def test_separate_penalty_instability_and_hidden_errors():
    rows, replies = panel()
    replies["schema"][0][2] = dict(rows[0][2], current="blocked")
    result = score(rows, replies)
    assert result["schema_minus_free_exact_pp"] == {"flat": -25, "nested": 0}
    for arm, penalty, excess in [("free", 50, 100), ("schema", 25, -100)]:
        a = result["arms"][arm]
        assert a["cancellation_penalty_pp"] == penalty
        assert a["nested"]["excess_order_pp"] == excess
        assert a["nested"]["hidden_errors"] == 2
        assert a["nested"]["reconstruction_given_correct_current"] == 0.5
        assert a["flat"]["reconstruction_given_correct_current"] == 1


def test_decline_and_invalid_are_distinct_and_no_empty_success():
    rows, replies = panel()
    for j, row in enumerate(replies["free"]):
        row[2] = "decline" if j % 2 else {}
    cell = score(rows, replies)["arms"]["free"]["nested"]
    assert cell["invalid"] == cell["decline"] == 2
    assert cell["excess_order_pp"] == -100
    assert cell["valid_only_excess_order_pp"] is None
    assert cell["reconstruction_given_correct_current"] is None


@pytest.mark.parametrize(
    "fault", ["arm", "short", "duplicate", "cross", "repeat", "evidence", "answer"]
)
def test_reject_unpaired_or_inconsistent_panels(fault):
    rows, replies = panel()
    if fault == "arm":
        del replies["free"]
    elif fault == "short":
        replies["schema"].pop()
    elif fault == "duplicate":
        rows[-1] = rows[0]
    elif fault == "cross":
        replies["free"].reverse()
    elif fault == "repeat":
        rows[1][0]["rule"] = "changed"
        for a in ARMS:
            replies[a][1][0] = digest(rows[1][0])
    elif fault == "evidence":
        for j in range(4):
            rows[j][0]["data"]["excluded"].remove([2, 0])
            for a in ARMS:
                replies[a][j][0] = digest(rows[j][0])
    else:
        replies["free"][0][2] = {"current": "posted"}
    with pytest.raises(ValueError):
        score(rows, replies)
