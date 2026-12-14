from collections import Counter
from evaluation.context_study import GROUPS, SLOTS, cases, corpus, exchange
from evaluation.context_results import counts
from evaluation.decoder_results import OPEN


def test_pairing():
    assert len({x[1] for x in cases()}) == 80
    for slot in SLOTS:
        rows = corpus(slot)
        assert len(rows) == len({r[1:] for r in rows}) == 80
        assert Counter(r[2] for r in rows) == {g: 16 for g in GROUPS}
        assert [r[1:] for r in rows] == [x[2:] for x in cases()]


def test_references():
    for j in range(2):
        for g in ("choice", "adoption"):
            pairs = [exchange(g, t, j) for t in range(4)]
            assert len({p[1] for p in pairs}) == 1
            assert len({p[0] for p in pairs}) == 4
        for t in range(4):
            selected = (
                exchange("choice", t, j)[0]
                .split(f"{j + 1}) ")[1]
                .split(f" {j + 2})")[0]
            )
            assert exchange("adoption", t, j)[0].endswith(selected)


def test_false_declines_and_abstention():
    assert counts(
        [("", t) for t in range(4)], ["decline", OPEN, "uncertain", "decline"]
    ) == dict(correct=2, wrong=1, unresolved=1, false_decline=1, real_decline=1)
