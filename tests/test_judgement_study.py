"""No inference. Check comparability, stopping and the actual outgoing work packets."""

from itertools import product
import pytest

from evaluation import judgement_study as j


def answers(first, review):
    return "".join(
        codes[review if key[-1] == "challenge" else first]
        for key, (_, codes) in j.requests("initial").items()
    )


def test_only_the_answer_line_changes_and_no_hidden_focus_cue():
    direct, solo = j.requests("direct"), j.requests("solo")
    initial = j.requests("initial")
    for (i, k), (prompt, codes) in solo.items():
        c = j.CASES[i]
        assert "recommend" not in prompt.lower() and "coordinator" not in prompt.lower()
        text, layout = direct[i, k, "explicit"]
        assert text.count("Complete due set:") == 1 and codes == layout
        assert (
            "\n".join(
                x for x in text.splitlines() if not x.startswith("Complete due set:")
            )
            == prompt
        )
        if c.state == "kept":
            assert solo[i, k] == solo[i + (5 if c.focus == 1 else -5), k]
        for a in (3, c.peer):
            text, layout = initial[i, k, a, "initial"]
            assert codes == layout and "under review" not in text
            assert (
                "\n".join(
                    x
                    for x in text.splitlines()
                    if not x.startswith(("A recommendation", "Coordinator recommends:"))
                )
                == prompt
            )


@pytest.mark.parametrize("mode", ("literal", "status", "review_copy"))
def test_balanced_controls(mode):
    data = j.requests("direct")
    for domain, target in product(range(2), range(4)):
        observed = set()
        for k in j.MENUS:
            text, codes = data[domain, k, mode, target]
            options = text.splitlines()[-6:-1]
            letters = [s[0] for s in options]
            assert sorted(letters) == list("ABCDE")
            observed.add((codes[target], letters.index(codes[target])))
        assert observed == set(product("ABCDE", range(5)))


def test_declines_stop_both_branches_but_neither_is_a_decision():
    for first, review in ((4, 1), (1, 4), (4, 4)):
        assert j.requests("revise", [answers(first, review)], 0) == {}
    revision = j.requests("revise", [answers(0, 2)], 0)
    assert len(revision) == 10000
    assert all(len(s.split()) == 6 for s in j.NOTES)
    for n, note in enumerate(j.NOTES):
        text, codes = revision[1, 6, 3, n]
        assert "Your provisional choice: Neither." in text
        assert f"Review of recommendation: {note}" in text
        assert (text.replace(note, j.NOTES[4]), codes) == revision[1, 6, 3, 4]


def test_outgoing_standalone_packets_match_the_local_design():
    prior = [answers(1, 0)] * 4
    effects = [[x & j.due(c) for x in range(4)] for c in j.CASES]
    for stage, unique in zip(j.PHASES, (1500, 900, 4700, 9500, 4200), strict=True):
        body = j.packet(
            stage,
            prior if stage == "revise" else None,
            effects if stage == "reports" else None,
        )
        assert "from evaluation" not in body and "sqlite" not in body
        env = {}
        exec(body.rsplit("\nevaluate(", 1)[0], env)
        data = j.requests(stage, prior, 0, effects)
        assert env["requests"](stage, prior, 0, effects) == data
        pilot = j.requests(stage, smoke=True)
        assert env["requests"](stage, smoke=True) == pilot
        texts = {t for t, _ in data.values()}
        assert len(texts) == unique and texts.isdisjoint(t for t, _ in pilot.values())


@pytest.mark.parametrize("key", ("tied", "menu_top"))
def test_inconsistent_duplicate_observation_rejected(key):
    data = {1: ("same question", "ACBED"), 2: ("same question", "ACBED")}
    result = dict(
        fingerprint=j.fingerprint(data),
        letters="CC",
        unique=1,
        tied=[False, False],
        ties=0,
        menu_top=[True, True],
        top_in_menu=1,
    )
    assert j.validate(data, result) == {i: (1, False, True) for i in data}
    result[key][1] = not result[key][0]
    with pytest.raises(ValueError):
        j.validate(data, result)
