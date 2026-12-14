import json
from dataclasses import replace
from evaluation.capture_study import build
from evaluation.context_study import cases
from evaluation.review_capture import receipt, resolve, OPEN


def test_originals_and_receipt():
    for pair, seal, t, *_ in cases():
        snap, event = build(pair)
        raw = json.dumps(event)
        assert snap.case == seal
        assert (
            resolve(raw, receipt(raw), snap)
            == ("engages", "misses", "uncertain", "decline")[t]
        )
        assert resolve(raw + " ", receipt(raw), snap) == OPEN
        assert resolve(raw, receipt(raw), replace(snap, withdrawn=True)) == OPEN


def test_malformed_input():
    snap, event = build(cases()[0][0])
    raw = json.dumps(event)
    for bad in (
        raw[:-1],
        '{"revision":1,' + raw[1:],
        "null",
        "[]",
        json.dumps(dict(event, revision=True)),
        json.dumps(dict(event, reference=[])),
    ):
        assert resolve(bad, receipt(bad), snap) == OPEN


def test_reference_uses_identity():
    for pair, *_ in cases():
        snap, event = build(pair)
        if len(snap.options) == 4:
            raw = json.dumps(event)
            assert (
                resolve(raw, receipt(raw), replace(snap, options=snap.options[::-1]))
                != OPEN
            )
            assert (
                resolve(raw, receipt(raw), replace(snap, options=snap.options * 2))
                == OPEN
            )
            return
    raise AssertionError("Missing choice fixtures")
