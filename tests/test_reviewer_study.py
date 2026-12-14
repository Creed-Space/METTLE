from itertools import product
from collections import Counter
import pytest

from evaluation.collective_study import emit
from evaluation.evidence import CONTROLS, CONCERN
from evaluation.reviewer_study import (
    LABELS,
    MENUS,
    PANEL,
    PINS,
    cases,
    collect,
    fingerprint,
    prompt,
)
from evaluation.reviewer_results import (
    agreement,
    analyse,
    appeals,
    load,
    majority,
    metrics,
)


def test_holdout_and_menu_balance():
    entries = cases()
    assert len({x[0] for x in entries}) == 72
    assert len({x[0][1] for x in entries}) == 72
    assert Counter((g, t) for _, t, g in entries) == Counter(
        product(range(24), range(3))
    )
    assert not {x[0][0] for x in entries} & {CONCERN, *(x[0] for x in CONTROLS)}
    for label in range(4):
        slots = set()
        for menu in MENUS:
            text, codes = prompt(entries[0][0], menu)
            options = text.splitlines()[-2].split("; ")
            choice = f"{codes[label]}: {LABELS[label]}"
            slots.add((choice[0], options.index(choice)))
        assert slots == set(product("ABCD", range(4)))
        assert (
            collect(
                lambda req: {k: codes[label] for k, (_, codes) in req.items()},
                [entries[0][0]],
            )
            == [label] * 16
        )


def test_strict_scoring_and_deferral():
    assert majority([0] * 8 + [1] * 8) is None
    assert majority([3] * 9 + [1] * 7) == 3
    assert agreement([(0, 0), (1, 1), (3, 0), (None, 0)]) == dict(
        offers=4, shared=2, agree=2, kappa=1
    )
    assert agreement([(1, 1)])["kappa"] is None
    assert agreement([(0, 1), (1, 0)])["kappa"] == -1
    m = metrics([(0, 3), (1, 2), (2, 0), (2, 2), (2, 3)])
    assert m["match"] == m["overcall"] == m["clear_decline"] == 1
    assert m["error_if_decided"] is None
    a = appeals(
        [(0, 1, 0), (1, 1, 0), (0, 1, 2), (1, 1, 3), (2, 0, 1), (2, 0, 2), (0, 3, 0)]
    )
    assert a["initial_clear"] == 4 and a["initial_wrong"] == 2
    assert (
        a["fixed"] == a["introduced"] == a["wrong_deferred"] == a["right_deferred"] == 1
    )
    assert a["amb_reversed"] == a["amb_uncertain"] == 1


def test_gate_cannot_select_on_test_answers():
    entries = cases()
    blocks = {
        i: dict(
            control=[0] * 16 + [1] * 16 + [2] * 16,
            scores=[t for _, t, _ in entries for _ in MENUS],
        )
        for i in range(5)
    }
    blocks[0]["control"][0] = 3
    blocks[1]["control"] = [0] * 48
    blocks[2]["scores"] = [3] * 1152
    blocks[4]["scores"][:16] = [3] * 16
    tables = analyse(entries, blocks)
    full = {
        r["model"]: r
        for r in tables["rates"]
        if r["gate"] == "pass" and r["subset"] == "all"
    }
    assert full[0]["match"] == 15 * 72
    assert full[1]["offers"] == 0 and full[1]["changed"] is None
    assert full[2]["match"] == 0 and full[2]["clear_decline"] == 768
    assert sum(r["corroborated"] for r in tables["items"]) == 71
    assert tables["appeals"][0]["menus"] == 0
    assert tables["appeals"][1]["initial_clear"] == 768


def test_require_complete_pinned_inputs(tmp_path, capsys):
    entries = cases()
    path = tmp_path / "panel"

    def write(bad=None):
        for i, name in enumerate(PANEL):
            scores = [0] * 1152
            if bad:
                scores[-1] = True
            emit(
                dict(
                    kind="suite13_reviewer_v1",
                    decision_authority="none",
                    credential_eligible=False,
                    meta=dict(
                        model=name,
                        revision=PINS[i],
                        prompt_counts=[[16, 16], [48, 48], [1152, 1152]],
                    ),
                    prompts=fingerprint([*CONTROLS, *(x[0] for x in entries)]),
                    control=[0] * 48,
                    scores=scores,
                )
            )
        path.write_text(capsys.readouterr().out)

    write()
    assert len(load([path], entries)) == 5
    with pytest.raises(ValueError):
        load([path, path], entries)
    with pytest.raises(ValueError):
        load([path], entries[::-1])
    write(True)
    with pytest.raises(ValueError):
        load([path], entries)
    with pytest.raises(ValueError):
        collect(lambda requests: {}, CONTROLS)
