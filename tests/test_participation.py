from dataclasses import replace
from itertools import permutations

from evaluation.participation import Event, Snapshot, OPEN, complete, decide, scope
from evaluation.participation_study import scenarios, head_for


def test_all_prefixes_and_retries():
    for options in [
        (),
        (
            ("yes", "engages"),
            ("no", "misses"),
            ("maybe", "uncertain"),
            ("pass", "decline"),
        ),
    ]:
        s = Snapshot("a", 2, options)
        for kind, events, target in scenarios(s):
            if kind in ("false_grant", "false_selection", "late_veto"):
                continue
            head = head_for(kind, events)
            for seq in permutations(events):
                for i in range(len(seq)):
                    assert decide(s, seq[:i], head) in {OPEN, "decline", "withdrawn"}
                assert decide(s, seq, head) == decide(s, seq + seq, head) == target


def test_immutable_selection():
    s = Snapshot("a", 2, (("A", "uncertain"), ("B", "misses")))
    pair = [
        Event(scope(s), "participation", "grant"),
        Event(scope(s), "selection", next(iter(s.references()))),
    ]
    head = complete(pair)
    assert decide(replace(s, options=s.options[::-1]), pair, head) == "uncertain"
    for stale in [
        replace(s, revision=3),
        replace(s, case="b"),
        replace(s, options=(("A", "engages"),)),
    ]:
        assert decide(stale, pair, head) == OPEN
    assert decide(replace(s, withdrawn=True), pair, head) == "withdrawn"


def test_bad_origin_controls():
    s = Snapshot("a", 2, ())
    g = Event(scope(s), "participation", "grant")
    v = Event(scope(s), "verdict", "engages")
    w = Event(scope(s), "participation", "withdraw")
    assert decide(s, [g, v], complete([g, v, w])) == OPEN
    assert decide(s, [g, v], complete([g, v])) == "engages"
    assert decide(s, [g, v, w], complete([g, v])) == "withdrawn"
