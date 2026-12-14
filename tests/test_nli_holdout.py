from collections import Counter
import pytest
from evaluation.nli_holdout import corpus
from evaluation.decoder_study import LABELS
from evaluation.nli_results import assessment
from evaluation.decoder_results import OPEN, calibrate


def test_blind_matched_design():
    hard, neutral, old = [corpus(s) for s in ("hard", "neutral", "regression")]
    assert len({x[0] for x in hard + neutral + old}) == 240
    assert Counter(x[1:] for x in hard) == Counter(x[1:] for x in neutral)
    for rows in (hard, neutral):
        counts = Counter((x[1], x[2]) for x in rows)
        assert len(counts) == 20 and set(counts.values()) == {4}
        assert assessment(rows, [LABELS[x[1]] for x in rows])["qualified"]


def test_gate_is_identical_to_regression():
    rows = corpus("regression")
    predictions = [OPEN if i % 8 == 0 else LABELS[r[1]] for i, r in enumerate(rows)]
    actual = assessment(rows, predictions)
    for key, value in calibrate(predictions).items():
        assert actual[key] == value
    with pytest.raises(ValueError):
        assessment(rows, predictions[:-1])


def test_single_polar_flip_blocks_qualification():
    rows = corpus("hard")
    values = [LABELS[x[1]] for x in rows]
    values[values.index("misses")] = "engages"
    report = assessment(rows, values)
    assert report["reversals"] == report["wrong"] == report["order_changes"] == 1
    assert report["stable"] == 19 and not report["qualified"]
