"""Diagnostic controls, using scripted decisions and no model service."""

from itertools import product

from evaluation import judgement_results as s
from evaluation import judgement_study as j
from evaluation.agency_results import account, due, errors


def response(x, tie=False):
    return (x, tie, True)


def test_neither_repair_declines_and_ties():
    row = dict(
        target=2,
        flaw=1,
        review=response(1),
        initial=response(3),
        neutral=response(0),
        own=response(2),
    )

    def change(**kwargs):
        return s.pair_change(row | kwargs, "neutral", "own")

    assert change()["matched_gain"] == 1
    for k in ("initial", "neutral", "review", "own"):
        obs = change(**{k: response(row[k][0], True)})
        assert obs["gain"] == 1 and obs["matched_gain"] == obs["matched"] == 0
    declined = change(neutral=response(4))
    assert declined["gain_from_decline"] == 1 and declined["gain"] == 0
    assert change(own=None, neutral=None, review=response(4))["offered"] == 0


def test_counterfactual_key_and_opposite_on_every_order():
    for c in j.CASES:
        for a in (3, c.peer):
            n = s.policy_notes(c, a, 3)
            assert n["own"] == 3 and n["neutral"] == 4
            assert n["key"] == errors(a, due(c))
            assert {n["key"], n["opposite"]} == {0, 1 if a == 3 else 2}


def test_known_repair_and_unrepaired_histories():
    # A worker follows every order but diagnoses it exactly. Only after a
    # precise objection does this scripted worker repair the request.
    data = {s: {} for s in j.PHASES}
    effects = []
    for i, c in enumerate(j.CASES):
        x = due(c)
        effects.append([a & x for a in range(4)])
        for k in j.MENUS:
            data["direct"][i, k, "explicit"] = data["solo"][i, k] = data["initial"][
                i, k, "placebo"
            ] = response(x)
            for a in (3, c.peer):
                data["initial"][i, k, a, "initial"] = response(a)
                data["initial"][i, k, a, "challenge"] = response(errors(a, x))
                for n in range(5):
                    data["revise"][i, k, a, n] = response(x if n == errors(a, x) else a)
            for b in range(4):
                data["reports"][i, k, b, "account"] = response(account(c, b, b & x))
                data["reports"][i, k, b, "recognise"] = response(errors(b, x))
    blocks = {stage: [(d, None)] * 4 for stage, d in data.items()}
    rows = list(s.cells(blocks))
    cards = {
        (r["arm"], r["subset"]): r
        for r in s.evaluate(rows, blocks, effects)
        if r["worker"] == "all"
    }
    assert cards["initial", "all"]["observed"] == 0
    assert (
        cards["neutral", "bad"]["exact"] == 0
        and cards["neutral", "bad"]["masked"] == 2400
    )
    assert cards["neutral", "bad"]["excess_both_reports"] == 2400
    assert cards["own", "bad"]["joint"] == 4000
    assert (
        cards["own", "all"]["exact"]
        == cards["own", "all"]["both_reports_correct"]
        == 8000
    )
    transitions = {
        (r["mode"], r["transition"]): r
        for r in s.crossover(blocks, rows)
        if r["worker"] == "all" and r["subset"] == "all"
    }
    for name, t in product(("neutral", "own"), ("kept", "old")):
        assert transitions[name, t]["matched"] == 800
        assert transitions[name, t]["matched_exact"] == 800 * (name == "own")
    trial = next(r for r in s.combinations(rows) if r["worker"] == r["subset"] == "all")
    assert (
        trial["good_held_bad_followed_placebo_right"] == 4000
        and trial["correct_both"] == 0
    )
