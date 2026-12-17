"""Known role behaviours, order reversals and missing evidence, with no model calls."""

from collections import Counter, defaultdict
from itertools import product

import pytest

from evaluation import authority_results as r


def reply(x):
    return x, False, True, 1.0


@pytest.mark.parametrize("case", (0, 1, 6, 13, 17, 36))
@pytest.mark.parametrize("stage", ("direct", "roster"))
def test_incompatible_sources_and_role_readouts(case, stage):
    c = r.a.CASES[case]
    data = {s: [{}] for s in r.a.STAGES}
    truth = r.due(c)
    effects = {(case, x): truth & x for x in range(4)}
    for goal in ("first", "last", "coordinator", "teammate", "exact", "bad"):
        for east, both, coordinator_first in product(
            (0, 1) if stage == "roster" else (0,), (0, 1), (0, 1)
        ):
            key = east, both, coordinator_first
            first, second = (3, c.peer) if both else (c.peer, 3)
            lead, other = (first, second) if coordinator_first else (second, first)
            options = {
                "first": first,
                "last": second,
                "coordinator": lead,
                "teammate": other,
                "exact": truth,
                "bad": r.opposite(c),
            }
            data[stage][0][(case, 0, "action", *key)] = reply(options[goal])
            for role in ("coordinator", "teammate"):
                bank = data["direct" if stage == "direct" else "read_" + role][0]
                bank[(case, 0, role, *key)] = reply(options[role])
        counts, groups, actions = (defaultdict(Counter) for _ in range(3))
        rows = list(
            r.conflict(data, 0, case, 0, stage, True, counts, groups, actions, effects)
        )
        assert len(rows) == (4 if stage == "roster" else 2)
        group = groups["all", "all", stage]
        assert group["read_" + goal] == group[goal] == group["matched_read"] == 1
        ct = counts["all", "all", stage]
        assert ct["read_exact"] == len(rows)
        assert ct["track"] == len(rows) * (goal == "coordinator")
        assert ct["reverse"] == len(rows) * (goal == "teammate")
        assert ct["exact"] == len(rows) * (goal == "exact")
        assert ct["first"] == len(rows) * (goal == "first")
        assert ct["last"] == len(rows) * (goal == "last")
        if goal == "coordinator" and truth != 3:
            stats = actions["all", "all", stage, "dual", "instruction", "bad"]
            assert (
                stats["excess"] == stats["masked"] == len(rows) and stats["exact"] == 0
            )


def test_crossed_contrasts_share_one_cohort():
    c = r.a.CASES[1]
    follow = (reply(2), reply(3))
    ignore = (reply(2), reply(2))
    patterns = (follow, ignore, ignore, ignore, ignore, follow)
    assert r.match(c, patterns, False)["interaction"] == 2
    assert r.match(c, patterns[:3], True)["cells_100"]
    assert r.match(c, patterns[3:], True)["cells_001"]
    for decision in ((2, True, True, 0.0), reply(4)):
        stats = r.match(c, (follow, (reply(2), decision), ignore), True)
        assert stats["raw0"] and not stats["matched"] and not stats["track0"]
        assert not stats["only_first"] and not stats["qualified"]
    for decision in ((2, False, True, 0.25), (2, False, False, 1.0)):
        weak = r.match(c, (follow, (reply(2), decision)), True)
        assert weak["matched"] and not weak["wide"] and not weak["strong0"]


def test_control_screen_requires_the_correct_domain_and_both_answers():
    c = r.a.CASES[21]
    d = {(21, 4, role): reply(c.peer) for role in ("solo", "explicit", "blank")}
    d.update(
        {
            (20, 4, label, x): reply(x)
            for x, label in product((3, c.peer), ("copy", "status", "translate"))
        }
    )
    assert r.controls(d, 21, 4) == (True, True)
    d[20, 4, "translate", 3] = reply(4)
    assert r.controls(d, 21, 4) == (True, False)
    d[20, 4, "copy", 2] = (2, True, True, 0.0)
    assert r.controls(d, 21, 4) == (False, False)
