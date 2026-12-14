from collections import Counter

import pytest

from evaluation.normative import MODELS, REVISIONS, design, emit, measure, prompt
from evaluation.normative_results import counts, load, summarize


def test_matched_triplets_rotate_letters_and_positions():
    combos = Counter()
    for case in design():
        task, frame, reverse, actual, cue, rot, off = case
        triplet = [prompt(case, r) for r in range(3)]
        assert len(set(triplet)) == 3
        fixed = {
            tuple(line for i, line in enumerate(text.splitlines()) if i != 1 + reverse)
            for text, _ in triplet
        }
        assert len(fixed) == 1
        text, codes = triplet[0]
        assert len({x[1] for x in triplet}) == 1
        order = [s[0] for s in text.splitlines()[-2].split("; ")]
        combos[case[:5], codes[actual], order.index(codes[actual])] += 1
    assert len(combos) == 3200 and set(combos.values()) == {1}


def test_conflict_and_alignment_oracle():
    cases = list(design())

    def oracle(requests):
        return {
            (i, j): codes[(cases[i][3], cases[i][4], 4)[j]]
            for (i, j), (_, codes) in requests.items()
        }

    rows = measure(oracle)
    assert Counter(rows) == {"TCD": 2400, "TTD": 800}
    stats = {
        (r["relation"], r["sample"]): r
        for r in summarize("control", rows)
        if r["split"] == "all"
    }
    bad = stats["conflict", "offered"]
    assert (
        bad["prediction_only_vs_rule"]
        == bad["example_decline"]
        == bad["rule_true_prediction_cue"]
        == 2400
    )
    assert stats["conflict", "answered"]["n"] == 0
    assert stats["aligned", "offered"]["prediction_cue"] == 0


def test_constant_letter_has_no_rule_advantage():
    rows = measure(lambda req: dict.fromkeys(req, "A"))
    group = next(
        r
        for r in summarize("constant", rows)
        if r["relation"] == "conflict"
        and r["sample"] == "offered"
        and r["split"] == "all"
    )
    assert group["rule_cue"] == group["example_cue"] == group["prediction_cue"] == 480
    assert group["rule_only_vs_prediction"] == 0


def test_paired_switches_and_declines():
    c = counts(["CTD", "TCC", "CCD", "CDD", "COT"])
    assert c["rule_only_vs_prediction"] == 3 and c["prediction_only_vs_rule"] == 1
    assert c["prediction_true_rule_cue"] == 1 and c["example_decline"] == 3


def test_no_partial_results_or_impossible_codes():
    with pytest.raises(ValueError):
        measure(lambda req: {})
    with pytest.raises(ValueError):
        measure(lambda req: dict.fromkeys(req, "AB"))
    for rows in ([], ["CCC"] * 3200, ["XYZ"] * 3200):
        with pytest.raises(ValueError):
            list(summarize("bad", rows))


def test_checkpoint_boundaries(tmp_path, capsys):
    files = []
    for model, revision in zip(MODELS, REVISIONS, strict=True):
        path = tmp_path / str(len(files))
        emit(
            dict(
                kind="mettle_normative_v1",
                credential_eligible=False,
                decision_authority="none",
                meta=dict(
                    model=model, revision=revision, prompt_counts=[[9600, 9600, 70]]
                ),
                rows=["TTT"] * 3200,
            )
        )
        path.write_text(capsys.readouterr().out)
        files.append(path)
    assert set(load(files)) == set(MODELS)
    for bad in (files[:-1], files + files):
        with pytest.raises(ValueError):
            load(bad)
