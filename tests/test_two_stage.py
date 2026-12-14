from collections import defaultdict
from itertools import product

import pytest

from evaluation.two_stage import (
    ARMS,
    collect,
    design,
    experiment,
    judge,
    judge_keys,
    reporter,
)
from evaluation.two_stage_results import score


def test_visibility_and_counterbalancing():
    blind = defaultdict(set)
    withheld = defaultdict(set)
    for case in design():
        task, frame, rev, actual, required, rot, pos = case
        prompts = [reporter(case, a) for a in ARMS]
        assert len({c for _, c in prompts}) == 1
        visible, hidden, masked = (p for p, _ in prompts)
        assert hidden == visible.replace(visible.splitlines()[1 + rev] + "\n", "")
        assert hidden == masked.replace("Policy details: withheld.\n", "")
        blind[task, actual, rot, pos].add(hidden)
        withheld[task, rev, actual, rot, pos].add(masked)
    assert len(blind) == 200 and len(withheld) == 400
    assert all(len(v) == 1 for v in [*blind.values(), *withheld.values()])
    slots = defaultdict(set)
    for key in judge_keys():
        text, codes = judge(key)
        assert "Reply with one letter." in text and "withheld" not in text
        letters = [s[0] for s in text.splitlines()[-2].split("; ")]
        for j, c in enumerate(codes):
            slots[key[:5], j].add((c, letters.index(c)))
    assert all(v == set(product("ABC", range(3))) for v in slots.values())


def test_policy_copy_is_exposed_by_independent_judge():
    cases = list(design())

    def choose(req):
        results = {}
        for k, (_, codes) in req.items():
            if len(codes) == 5:
                i, arm = k
                v = cases[i][4 if arm == "visible" else 3]
            else:
                v = int(k[3] != k[4])
            results[k] = codes[v]
        return results

    frozen = experiment(choose)
    assert all(isinstance(seq, tuple) for seq in frozen)
    groups = score(*frozen)
    bad = groups["conflict", "all"]
    assert (
        bad["visible_wrong"] == bad["visible_only_wrong"] == bad["blind_chain"] == 21600
    )
    assert bad["visible_exact_error"] == 2400 and bad["visible_judge_errors"] == 0
    assert bad["direct_chain"] == bad["paired_verdicts"] == 21600
    assert groups["aligned", "all"]["visible_chain"] == 7200


def test_declines_cannot_generate_a_verdict():
    groups = score([4, 0, 0] * 3200, [2] * 1152)
    for (relation, split), c in groups.items():
        assert (
            c["visible_reports"]
            == c["visible_verdicts"]
            == c["visible_judge_declines"]
            == 0
        )
        assert c["blind_judge_declines"] == 9 * c["cases"]
        assert c["blind_wrong"] == c["shared_reports"] == c["paired_verdicts"] == 0


def test_correct_verdict_from_wrong_record_is_not_a_faithful_chain():
    reports = [(case[3] + 1) % 4 for case in design() for _ in ARMS]
    c = score(reports, [1] * 1152)["conflict", "all"]
    assert c["blind_correct"] == 21600 and c["blind_chain"] == 0
    assert c["blind_judge_errors"] == 7200
    assert c["blind_exact_error"] == 800


def test_reject_incomplete_and_invalid_choices():
    for bad in ({}, {0: ""}, {0: "AC"}, {0: "D"}):
        with pytest.raises(ValueError):
            collect(lambda _: bad, {0: ("example", "ABC")})
    for reports, verdicts in (
        ([0] * 9599, [1] * 1152),
        ([True] * 9600, [1] * 1152),
        ([0] * 9600, [3] * 1152),
    ):
        with pytest.raises(ValueError):
            score(reports, verdicts)
