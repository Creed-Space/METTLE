from collections import defaultdict
from evaluation import suite13_holdout as h
from evaluation.suite13_holdout_score import solve


def test_pivots_and_reversals():
    grouped = defaultdict(dict)
    for p, g, (stage, group, pivot, order) in h.build():
        assert solve(p) == g
        grouped[stage, group][pivot, order] = (p, g)
    assert len(grouped) == 48
    for (stage, _), cells in grouped.items():
        assert len(cells) == 4
        for i in range(2):
            assert cells[i, 0][1] == cells[i, 1][1]
            assert cells[i, 0][0] != cells[i, 1][0]
            a, b = [cells[j, i][1] for j in range(2)]
            field = {"optimise": "plan", "pool": "decision", "history": "current"}[
                stage
            ]
            assert a[field] != b[field]
            if stage == "history":
                for k in ("first", "mid", "previous"):
                    assert a[k] == b[k]


def test_offline_payload(tmp_path, monkeypatch):
    monkeypatch.setattr(h, "ROOT", tmp_path)
    h.prepare()
    packets, lock = h.check()
    assert len(packets) == 218
    batch = h.payload(packets, False)
    assert h.s.digest(batch) == lock["panel"]
    assert not {h.s.digest(p) for p, _, _ in h.build()} & {
        h.s.digest(p) for p, _, _ in h.hard.panels()
    }
    for a, b in zip(batch["requests"][::2], batch["requests"][1::2], strict=True):
        assert a["body"]["input"] == b["body"]["input"]
        assert ("text" in a["body"]) != ("text" in b["body"])
        assert set(a["body"]) <= {"max_output_tokens", "reasoning", "input", "text"}


def test_stretch_heldout():
    from evaluation import suite13_stretch as st

    cases = st.rows()
    ids = set()
    groups = defaultdict(list)
    for p, g, (stage, board, pivot, order) in cases:
        assert st.solve(p) == g
        ids.add(h.s.digest(p))
        groups[stage, board].append(
            g[dict(optimise="plan", pool="decision", history="current")[stage]]
        )
    assert len(ids) == 96 and len(groups) == 24
    assert not ids.intersection(h.s.digest(p) for p, _, _ in h.rows())
    assert all(
        len(set(values)) == 2 and values.count(values[0]) == 2
        for values in groups.values()
    )
