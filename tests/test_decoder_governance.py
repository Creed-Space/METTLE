from dataclasses import replace
import json
import pytest

from evaluation.decoder_results import calibrate, decode, OPEN, LABELS, probes
from evaluation.reciprocal import Docket, Examiner, Snapshot
from evaluation.role_probes import contrasts

TRUTH = tuple(LABELS[x[1]] for x in probes())
TEXTS = ("The review engages the point.", "It addresses the question.")


def panel(texts=TEXTS):
    a, b, c = [
        Examiner(str(i), str(i), TRUTH, tuple(("engages", t) for t in texts))
        for i in range(3)
    ]
    return Snapshot(("participant",), texts, (a, b), c)


def test_controls_and_thresholds():
    assert len(set(x[0] for x in probes())) == 80 and len(contrasts()) == 20
    assert calibrate(TRUTH)["qualified"]
    assert not calibrate(tuple("misses" if v == "engages" else v for v in TRUTH))[
        "qualified"
    ]
    assert decode(0, [0.8, 0.7, 0, 0], "") == OPEN
    assert decode(1, [0, 0.4, 0, 0.2], "") == "misses"
    with pytest.raises(ValueError):
        decode(0, [True, 0, 0, 0], "")


def test_extraction_not_boolean_coercion():
    row = dict(
        participating=False, determinate=None, responsive=None, quote="I decline"
    )
    assert decode(2, json.dumps(row), "I decline.") == "decline"
    for change in [
        dict(quote="I refuse"),
        dict(quote="I"),
        dict(determinate=False),
        dict(participating=0),
    ]:
        assert decode(2, json.dumps(row | change), "I decline.") == OPEN
    assert decode(2, '{"quote":"I decline","quote":"I refuse"}', "I decline.") == OPEN


def test_calibration_challenge_and_better_panel():
    s = panel()
    bad = replace(s.appeal, controls=(OPEN,) * 80)
    d = Docket(replace(s, appeal=bad))
    first = d.head
    proof = d.challenge(first, 2, "calibration")
    assert (
        proof["upheld"]
        and proof["proof"]["observed"] == OPEN
        and proof["result"] == OPEN
    )
    with pytest.raises(ValueError):
        d.update(first, s)
    assert not d.update(d.head, replace(s, appeal=replace(bad, revision="equal")))
    assert d.update(d.head, replace(s, appeal=replace(s.appeal, revision="stronger")))
    assert d.challenge(d.head, 2, "interpretation")["result"] == "engages"
    assert s.evaluate()["standing"] == "unchanged"


def test_append_only_evidence_and_replay():
    p = panel(TEXTS[:1])
    d = Docket(p)
    assert d.challenge(d.head, 0, "paraphrase")["upheld"]
    assert not d.update(d.head, p)
    with pytest.raises(ValueError):
        d.update(d.head, panel(TEXTS[::-1]))
    assert d.update(d.head, panel())
    assert not d.update(d.head, panel())
    d._events[0]["detail"]["standing"] = "revoked"
    with pytest.raises(ValueError):
        d.verify(d.head)


def test_freshness_quotes_and_disagreement():
    p = panel()
    for family in ("0", "participant"):
        s = replace(p, appeal=replace(p.appeal, family=family))
        d = Docket(s)
        assert d.challenge(d.head, 0, "independence")["upheld"]
        assert s.evaluate()["interpretation"] == OPEN
    for claims in [
        (("engages", "invented quote"),) * 2,
        tuple(("misses", t) for t in TEXTS),
        (("engages", TEXTS[0]), ("misses", TEXTS[1])),
    ]:
        s = replace(p, appeal=replace(p.appeal, claims=claims))
        assert s.evaluate()["interpretation"] == OPEN
