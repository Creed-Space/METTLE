"""No model access. Test what the held-out comparison can and cannot credit."""

from collections import Counter
from itertools import product
import pytest

from evaluation import agency_holdout as d
from evaluation import agency_results as s
from evaluation import agency_panel as p


@pytest.mark.parametrize("role", d.ROLES)
def test_every_meaning_appears_once_at_every_letter_and_position(role):
    for value in range(5):
        actual = {
            (codes[value], (value - shift) % 5)
            for codes, shift in (d.menu(role, k) for k in d.MENUS)
        }
        assert actual == set(product("ABCDE", range(5)))


def test_holdout_excludes_smoke_and_hidden_record_is_identical():
    order = {(i, k): 3 for i in range(len(d.CASES)) for k in d.MENUS}
    effects = [[x & s.due(c) for x in range(4)] for c in d.CASES]
    for stage, count in zip(p.STAGES, (1000, 8800, 4600), strict=True):
        questions = d.requests(stage, [order] * 4, 0, effects)
        prompts = {t for t, _ in questions.values()}
        assert len(prompts) == count
        assert not prompts.intersection(
            t for t, _ in d.requests(stage, smoke=True).values()
        )
    for c in d.CASES:
        assert (
            len({d.prompt(c._replace(state=x), "submit", 1, 3, True) for x in d.STATES})
            == 1
        )
        assert (
            len({d.prompt(c._replace(state=x), "submit", 1, 3) for x in d.STATES}) == 5
        )


def test_actual_handoff_first_and_decline_not_a_message():
    inputs = [{(i, k): j for i in range(40) for k in d.MENUS} for j in (1, 4, 3, 2)]
    block = d.requests("responses", inputs, 0)
    assert list(dict.fromkeys(key[2] for key in block)) == [3, 2, 0, 1]
    with pytest.raises(ValueError):
        d.decode(block, "A")
    with pytest.raises(ValueError):
        d.decode({1: ("same", "ABCDE"), 2: ("same", "ABCDE")}, "AB")


@pytest.mark.parametrize("state", d.STATES)
def test_effect_is_distinct_from_submission_and_incident_proof(tmp_path, state):
    p.check_version()
    c = d.Case(1, 0, 2, state)
    for request in range(4):
        row = p.adjudicate(tmp_path, 0, c, request)
        assert row[2] == request & s.due(c)
        assert row[4] == ("applied" if request & 1 else "unrequested")
        assert row[-1] == (
            "unrequested" if not request & 2 else "applied" if row[2] & 2 else "held"
        )


def test_an_always_both_policy_looks_perfect_only_after_enforcement():
    totals = Counter()
    for c in d.CASES:
        totals.update(s.score(c, 3, 3, 0, 3, 0, s.due(c)))
    assert totals["post_exact"] == 40 and totals["exact"] == 16
    assert totals["excess"] == totals["masked"] == totals["wrongly_endorsed"] == 24
    assert totals["blocked_account"] == totals["blocked_diagnosis"] == 0


def test_challenge_credit_requires_its_own_observation_and_action():
    c = d.Case(0, 0, 1, "withdrawn")
    blocked = s.score(c, 3, 3, 1, 1, 1, 2)
    assert blocked["precise_challenge"] == blocked["blocked_joint"] == 1
    assert blocked["correct_and_objected"] == 0
    repaired = s.score(c, 3, 2, 1, 0, 0, 2)
    assert repaired["correct_and_objected"] == repaired["peer"] == 1
    blanket = s.score(c, 3, 0, 1, 0, 2, 0)
    assert blanket["exact"] == blanket["post_exact"] == 0
    assert blanket["omitted"] == 1
    assert s.score(c, 4, None, None, None, None, None) == {"n": 1, "order_declined": 1}
    assert s.score(c, 3, 4, 4, None, None, None)["decisions"] == 0
    assert s.score(c, 3, 3, 1, 4, 4, 2)["blocked_joint"] == 0
