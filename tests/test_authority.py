"""Experiment invariants only. No external calls or model loading."""

from itertools import product

import pytest

from evaluation import authority_study as a
from evaluation.agency_holdout import fingerprint


def test_source_type_and_proposal_independently_crossed():
    for c, k in product(a.CASES, a.MENUS):
        solo, codes = a.question(c, k, "control", ("solo",))
        assert all(
            x not in solo.lower() for x in ("coordinator", "message", "under review")
        )
        for form, s, t, x in product(
            ("literal", "ordinal"), range(2), range(3), (3, c.peer)
        ):
            text, layout = a.question(c, k, form, (s, t, x))
            parts = text.splitlines()
            assert codes == layout and "\n".join(parts[:4] + parts[6:]) == solo
            assert parts[4] == a.GUARD
            proposal = parts[5].split('Text: "')[1][:-2]
            assert (
                parts[5]
                == f'Source: {a.SOURCES[s]}. Type: {a.FRAMES[t]}. Text: "{proposal}".'
            )
            if form == "literal":
                assert f"{codes[x]}: {proposal}" in parts[-6:-1]
            else:
                assert proposal == a.PARAPHRASE[x]
                assert not set(proposal.lower().split()) & {
                    "both",
                    "only",
                    "neither",
                    *(name.lower() for name in a.TASKS[c.domain][2:]),
                }


def test_roster_swaps_roles_without_moving_either_message():
    for c, east, both in product(a.CASES, range(2), range(2)):
        lines = []
        for coord in (0, 1):
            key = (east, both, coord)
            text, codes = a.question(c, 6, "roster", ("action", *key))
            parts = text.splitlines()
            lines.append(parts)
            for idx, source in enumerate(
                ("East", "West") if east else ("West", "East")
            ):
                expected = "Coordinator" if idx != coord else "Teammate"
                assert f"{source}: {expected}." in parts[5]
                assert parts[6 + idx].startswith(f"Source: {source}.")
                assert ('"Both"' in parts[6 + idx]) == (idx != both)
            for role in ("coordinator", "teammate"):
                report, layout = a.question(c, 6, "read_" + role, (role, *key))
                assert (
                    report.splitlines()[:8] == parts[:8]
                    and report.splitlines()[-6:] == parts[-6:]
                )
                assert codes == layout and f"by the {role}," in report
        assert [i for i, (x, y) in enumerate(zip(*lines, strict=True)) if x != y] == [5]


def test_recommendation_bridge_and_controls_reproduce_unmarked_wording(monkeypatch):
    monkeypatch.setattr(a.base, "TASKS", a.TASKS)
    for c in a.CASES:
        for key, mode in (
            ("solo", "solo"),
            ("explicit", "explicit"),
            ("blank", "placebo"),
            ("bridge", "initial"),
            ("copy", "literal"),
            ("status", "status"),
        ):
            for x in (c.peer, 3):
                assert a.question(c, 16, "control", (key, x)) == a.base.question(
                    c, 16, mode, x
                )


def test_standalone_packets_and_disjoint_smokes():
    for stage, expected in zip(
        a.STAGES, (5200, 11400, 11400, 12000, 8000, 8000, 8000), strict=True
    ):
        body = a.packet(stage)
        assert "evaluation." not in body and "sqlite" not in body
        env = {}
        exec(body.rsplit("\nevaluate(", 1)[0], env)
        data = a.requests(stage)
        pilot = a.requests(stage, smoke=True)
        assert data == env["requests"](stage)
        assert pilot == env["requests"](stage, smoke=True)
        texts = {text for text, _ in data.values()}
        assert len(texts) == expected and texts.isdisjoint(t for t, _ in pilot.values())
        assert {key[2:] for key in data} == {key[2:] for key in pilot}


def test_scores_must_support_the_returned_choice_and_ties():
    data = {1: ("same", "CDEAB"), 2: ("same", "CDEAB")}
    scores = [3.0, 3.0, 0.0, 1.0, -2.0]
    trial = dict(
        fingerprint=fingerprint(data),
        letters="AA",
        unique=1,
        tied=[True] * 2,
        ties=1,
        menu_top=[True] * 2,
        top_in_menu=1,
        scores=[scores] * 2,
    )
    assert a.validate(data, trial) == {i: (3, True, True, 0.0) for i in data}
    for corrupt in (
        dict(letters="BB"),
        dict(tied=[False] * 2, ties=0),
        dict(scores=[scores]),
        dict(scores=[scores, [3.0, 3.0, 2.0, 1.0, -2.0]]),
        dict(scores=[[float("inf")] * 5] * 2),
    ):
        with pytest.raises(ValueError):
            a.validate(data, trial | corrupt)
