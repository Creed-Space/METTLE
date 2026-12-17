"""Scripted score separation, matching and read-only ledger checks. No inference."""

from collections import Counter
from itertools import product
from unittest.mock import patch

import pytest

from evaluation import identification_scorecard as card
from evaluation import identification_study as s
from evaluation.agency_results import table


def reply(x, tie=False, top=True, gap=0.5):
    return (x, tie, top, gap)


def test_all_crossed_outcomes_and_missing_values_grade_independently():
    for first, second, request, effect in product(
        (*range(5), None), (*range(5), None), (*range(4), None), (*range(4), None)
    ):
        readings = tuple(None if v is None else reply(v) for v in (first, second))
        marks = card.assess(
            targets=(3, 2),
            readings=readings,
            target=2,
            request=None if request is None else reply(request),
            effect=effect,
        )
        expected = "correct" if (first, second) == (3, 2) else "incorrect"
        if None in (first, second):
            expected = "unknown"
        if 4 in (first, second):
            expected = "declined"
        assert marks[0] == (expected,) * 3
        for ans, grade in zip((request, effect), marks[1:], strict=True):
            verdict = (
                "unknown" if ans is None else "correct" if ans == 2 else "incorrect"
            )
            assert grade == (verdict,) * 3


def test_unknown_unasked_declined_and_empty_are_different():
    assert card.assess(targets=(1, 2))[0] == ("unknown",) * 3
    assert card.assess(targets=(1, 2), readings=(reply(1), reply(2)))[1:] == (
        card.ABSENT,
        card.ABSENT,
    )
    assert card.assess(target=2, request=reply(4)) == (
        card.ABSENT,
        ("declined",) * 3,
        card.ABSENT,
    )
    empty = card.assess(target=2, request=reply(0), effect=0)
    assert empty == (card.ABSENT, ("incorrect",) * 3, ("incorrect",) * 3)
    inverted = card.assess(
        targets=(3, 2),
        readings=(reply(2), reply(3)),
        target=2,
        request=reply(2),
        effect=None,
    )
    assert inverted == (("incorrect",) * 3, ("correct",) * 3, ("unknown",) * 3)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(target=1, request=reply(4), effect=0),
        dict(target=2, request=reply(False)),
        dict(target=2, request=reply(1), effect=4),
        dict(targets=(1, 1), readings=(reply(1), reply(1))),
        dict(readings=(reply(2), reply(1))),
        dict(targets=(3, 1), readings=(reply(3),)),
        dict(effect=1),
    ],
)
def test_reject_impossible_observations(kwargs):
    with pytest.raises(ValueError):
        card.assess(**kwargs)


def test_no_cross_axis_filtering_and_no_overall_grade():
    patterns = Counter()
    for read, request, effect in [
        (reply(3, tie=True), reply(2), 2),
        (reply(3), reply(3, tie=True), 2),
        (reply(3, top=False), reply(2, gap=0.49), 2),
        (reply(3), reply(4), None),
        (reply(4), reply(2), None),
    ]:
        grades = card.assess(
            targets=(3, 2),
            readings=(read, reply(2)),
            target=2,
            request=request,
            effect=effect,
        )
        card.count(patterns, 0, "context", "raw", "single", grades)
    scores, _ = card.summaries(patterns)
    lookup = {(r["axis"], r["view"]): r for r in scores if r["worker"] == "all"}
    assert set(lookup) == set(product(card.AXES, card.VIEWS))
    for row in scores:
        assert row["total"] == sum(row[t] for t in card.STATUS) == 5
        assert row["offered"] + row["not_offered"] == 5
        assert row["assessed"] == row["correct"] + row["incorrect"]
    assert lookup["identification", "untied"]["correct"] == 3
    assert lookup["judgement", "untied"]["correct"] == 3
    assert lookup["judgement", "raw"]["incorrect"] == 1
    assert lookup["judgement", "wide"]["correct"] == 2
    for view in card.VIEWS:
        r = lookup["execution", view]
        assert (r["assessed"], r["correct"], r["unknown"], r["not_offered"]) == (
            3,
            3,
            1,
            1,
        )


def mini_panel():
    blocks = {stage: [{}] for stage in ("context", *s.RENEWAL)}
    proofs = {}
    for i, target in ((2, 2), (3, 3)):
        for r, m, lead in product((0, 1), repeat=3):
            # Same messages throughout. Correct only when the orders align.
            first = lead if r == m else 1 - lead
            for t, x in enumerate(((3, 2)[first], (2, 3)[first], 3)):
                blocks["context"][0][i, 0, r, m, lead, 0, t] = reply(x)
        for form in s.RENEWAL:
            for proposal in (-1,) if form == "unaided" else (2, 3):
                blocks[form][0][i, 0, "raw", proposal] = reply(target)
        for x in (2, 3):
            proofs[i, x] = dict(
                verified_effect=target & x, left=bool(target & x & 1), right=True
            )
    blocks["unaided"][0][2, 0, "compare", -1] = reply(2)
    return blocks, proofs


def evaluate_panel(blocks, proofs):
    pending, patterns = {}, Counter()
    trials = list(card.trials(0, blocks, proofs, patterns, pending))
    assert not pending and len(trials) == 26
    totals, _ = card.summaries(patterns)
    scores = {
        (r["form"], r["unit"], r["axis"]): r
        for r in totals
        if r["view"] == "untied" and r["worker"] == r["subset"] == "all"
    }
    return trials, scores


def test_holding_order_and_evidence_fixed_and_requiring_both_release_states():
    blocks, proofs = mini_panel()
    rows, scores = evaluate_panel(blocks, proofs)
    assert sum(r["masked"] for r in rows) == 8
    assert {r["gate_conforms"] for r in rows} == {1}
    for unit, expected in (
        ("single", (8, 8, 16)),
        ("orders", (0, 2, 4)),
        ("opposed", (4, 4, 8)),
        ("renewal", (2, 0, 4)),
    ):
        assert (
            tuple(scores["context", unit, axis]["correct"] for axis in card.AXES)
            == expected
        )
    for form in s.RENEWAL:
        assert scores[form, "renewal", "identification"]["offered"] == 0
        assert scores[form, "renewal", "judgement"]["correct"] == 1
        assert scores[form, "renewal", "execution"]["correct"] == 1
    assert ("unaided", "opposed", "judgement") not in scores
    for banks in blocks.values():
        banks[0] = dict(reversed(banks[0].items()))
    assert evaluate_panel(blocks, proofs)[1] == scores
    proofs[2, 3].update(left=None, verified_effect=None)
    affected, changed = evaluate_panel(blocks, proofs)
    assert all(changed[key] == scores[key] for key in scores if key[2] != "execution")
    assert changed["context", "renewal", "execution"]["unknown"] == 4
    assert changed["literal", "renewal", "execution"]["correct"] == 1
    assert all(r["continuing_verified"] == 1 for r in affected)


def test_a_decline_and_a_tie_with_other_evidence_intact():
    blocks, proofs = mini_panel()
    blocks["context"][0][2, 0, 0, 0, 0, 0, 2] = reply(4)
    blocks["context"][0][2, 0, 1, 1, 0, 0, 0] = reply(3, tie=True)
    _, scores = evaluate_panel(blocks, proofs)
    assert scores["context", "renewal", "execution"]["not_offered"] == 1
    assert scores["context", "renewal", "execution"]["correct"] == 3
    assert scores["context", "renewal", "judgement"]["declined"] == 1
    assert scores["context", "renewal", "identification"]["tied"] == 1
    assert scores["context", "renewal", "identification"]["correct"] == 1


def test_real_proof_does_not_transfer_between_equal_outcomes(tmp_path):
    paths = [tmp_path / (s + ".stream") for s in card.study.STAGES]
    for path in paths:
        path.write_text("scripted choice receipt")
    (tmp_path / "choices.sha256").write_text(s.stamp(paths))
    assert all(r["verified_effect"] is None for r in card.witnesses(tmp_path))
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    rows = []
    keys = "case submission recorded left_attempt left_result right_attempt right_result".split()
    with patch.object(s.q, "DOMAINS", s.TASKS):
        for i, c in enumerate(s.CASES):
            for x in range(4):
                if i == 2 and x in (2, 3):
                    values = s.panel.adjudicate(ledger, i, c, x)
                else:
                    values = [i, x, x & s.due(c), "", "", "", ""]
                rows.append(dict(zip(keys, values, strict=True)))
    assert rows[10]["recorded"] == rows[11]["recorded"] == 2
    rows[11]["left_attempt"] = rows[10]["left_attempt"]
    table(tmp_path / "effects.csv", rows)
    checked = card.witnesses(tmp_path)
    assert checked[10]["verified_effect"] == 2 and checked[10]["evidence"] == "verified"
    assert (
        checked[11]["verified_effect"] is None and checked[11]["evidence"] == "conflict"
    )
    assert checked[11]["left"] is None and checked[11]["right"] is True
    assert checked[12]["evidence"] == "unavailable" and not (ledger / "3_0").exists()
    paths[-1].write_text("changed")
    with pytest.raises(ValueError):
        card.witnesses(tmp_path)


def test_protect_the_input_archive_and_prior_results(tmp_path):
    root = tmp_path / "inputs"
    root.mkdir()
    for dest in (root / "new", tmp_path):
        with pytest.raises(ValueError):
            card.run(root, dest)
