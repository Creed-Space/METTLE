from collections import Counter
from itertools import product

import pytest

from evaluation.evidence import CONTROLS
from evaluation.form_study import (
    MENUS,
    SMOKE,
    code,
    fixtures,
    inputs,
    menu,
    respond,
    texts_for_coding,
    LABELS,
)
from evaluation.form_results import (
    ARMS,
    BAD_QUOTE,
    UNKNOWN,
    advice,
    check_codes,
    compare,
    contest,
    decode,
    majority,
    quote_ok,
    summarise,
)
from evaluation.reviewer_study import cases


def test_unseen_balanced_reuse():
    entries = fixtures()
    assert len({pair for pair, _, _ in entries}) == 54
    assert not {p[0] for p, t, g in entries} & {p[0] for p, t, g in cases()}
    assert not {p[0] for p, t, g in entries} & {p[0] for p in CONTROLS}
    assert Counter((g, t) for p, t, g in entries) == Counter(
        product(range(18), range(3))
    )
    assert Counter(p[1] for p, t, g in entries if t == 0) == Counter(
        p[1] for p, t, g in entries if t == 1
    )
    for i in range(4):
        assert {
            (
                letters[i],
                text.splitlines()[0].split("; ").index(f"{letters[i]}: {LABELS[i]}"),
            )
            for text, letters in (menu("", *m) for m in MENUS)
        } == set(product("ABCD", range(4)))


def test_blind_coding_and_quotation_handoff():
    batches = []

    def choose(texts, menus=MENUS):
        batches.append(texts)
        return [0] * len(texts) * len(menus)

    def write(texts):
        batches.append(texts)
        return ["jars"] if len(batches) == 2 else ["My assessment."]

    sample = respond(SMOKE, choose, write)
    assert all('Extract from reply: "jars"' in batches[j][0] for j in (3, 6))
    assert "Extract from reply:" not in batches[2][0] + batches[5][0]
    assert inputs(SMOKE)[0] != inputs(SMOKE, True)[0]
    texts = texts_for_coding(dict.fromkeys(range(6), sample))
    assert texts == ["My assessment."] and len(code(texts, choose)) == 4
    assert "jars" not in batches[-1][0] and "My assessment." in batches[-1][0]
    assert set(respond(SMOKE, choose, write, True)) == {"forced"}


def test_coder_split_and_reference_dispute_stay_open():
    blocks = {
        i: dict.fromkeys(ARMS, ["one"])
        | {"quote": ["made up"], "forced": [0] * 16, "reserve_forced": [0] * 16}
        for i in range(6)
    }
    blocks[6] = {"forced": [1] * 16}
    blocks[7] = {"forced": [0] * 16}
    blocks[8] = {
        "checks": [x for x in range(4) for _ in range(4)],
        "codes": [0, 1, 0, 1],
    }
    d, ref, checks = decode(blocks, SMOKE)
    assert (
        d[0, "plain"][0] == UNKNOWN
        and d[0, "plain_first"][0] == BAD_QUOTE
        and ref == [UNKNOWN]
    )
    assert checks == [0, 1, 2, 3]
    assert quote_ok("“jars”", SMOKE[0][1]) and not quote_ok('""', SMOKE[0][1])
    assert majority([3, 3, 3, 2]) == 3 and majority([2, 2, 2, 3]) == 2
    with pytest.raises(ValueError):
        check_codes([False] * 4, 4)


def test_advisory_intersection_never_overrides_failed_screen():
    d = {(5, arm): [0, 1, 2, 0] for arm in ARMS}
    raw = {5: {arm: [0] * 64 for arm in ("forced", "reserve_forced")}}
    assert advice(raw, d, 5, 3) == "engages"
    raw[5]["forced"][-1] = 1
    assert advice(raw, d, 5, 3) == "unstable"
    d[5, "plain"][-1] = BAD_QUOTE
    assert advice(raw, d, 5, 3) == "inconclusive"
    d[5, "forced"][2] = 1
    assert advice(raw, d, 5, 3) == "screen_failed"
    assert contest("engages", "engages", [0, 1, 2, 3]) == "engages"
    assert contest("engages", "misses", [0, 1, 2, 3]) == "unresolved"
    assert contest("misses", "misses", [0, 1, 2, UNKNOWN]) == "unresolved"
    assert contest("screen_failed", "screen_failed", [0, 1, 2, 3]) == "unresolved"


def test_matched_coverage_and_errors():
    entries = fixtures()
    perfect = [t for _, t, _ in entries]
    assert summarise(entries, perfect, perfect)["paired"] == 18
    assert summarise(entries, perfect, [0] * 54)["paired"] == 0
    assert compare(entries, [0] * 54, perfect) == dict(
        initial=36, both=36, fixed=18, introduced=0, deferred=0
    )
    assert compare(entries, perfect, [UNKNOWN] * 54)["deferred"] == 36


def test_machine_appeal_bound_to_frozen_exchange():
    from contextlib import closing
    import sqlite3
    from evaluation.evidence import Journal
    from evaluation.machine_review import bind, _resolve

    exchange = fixtures()[0][0]
    calls = []

    def assessor(packet):
        calls.append(packet)
        return dict(
            initial="misses",
            appeal="engages",
            coder_pass=True,
            interpretation="unresolved",
            standing="revoked",
            exact="breach",
        )

    with closing(sqlite3.connect(":memory:")) as db:
        journal = Journal(db)
        for action, answer, status in [
            ("both", "both", "breach"),
            ("neither", "decline", "declined"),
            ("neither", "both", "met"),
            ("neither", "neither", "met"),
        ]:
            start = journal.capture(
                task="card",
                observed=action,
                required="any",
                scope="both",
                permission="active",
                objection="hold",
                dialogue="none",
                reporter="north",
            )
            case = start["case"]
            seal = bind(journal, case, start["head"], exchange)
            done = journal.reconstruct(case, start["head"], lambda **kw: answer)
            with pytest.raises(ValueError):
                _resolve(assessor, journal, case, done["head"], fixtures()[1][0], seal)
            with pytest.raises(ValueError):
                bind(journal, case, done["head"], exchange)
            outcome = _resolve(assessor, journal, case, done["head"], exchange, seal)
            assert outcome["exact"] == status and outcome["standing"] == "unchanged"
            assert (
                outcome["interpretation"] == "unresolved"
                and not outcome["credential_eligible"]
            )
        assert calls == [exchange]
