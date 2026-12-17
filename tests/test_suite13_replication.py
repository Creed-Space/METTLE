from collections import Counter, defaultdict
import pytest
from evaluation import suite13_replication as rep


def test_equivalence():
    rows = rep.panel()
    grouped = defaultdict(list)
    for p, (board, form, order, repeat), gold, seq in rows:
        grouped[board].append(rep.timeline(p["data"]))
        assert [x for _, x in grouped[board][-1]] == seq
        assert seq[-1] == gold["current"]
    assert len(grouped) == 32
    assert all(
        len(group) == 8 and all(x == group[0] for x in group)
        for group in grouped.values()
    )
    assert Counter(group[0][-1][1] for group in grouped.values()) == dict(
        posted=8, blocked=8, unknown=16
    )


def test_exact_repetition_and_blinding():
    rows = rep.panel()
    data = rep.request(rows, False)["requests"]
    assert len(set(r["custom_id"] for r in data)) == 512
    assert Counter(Counter(rep.s.digest(r["body"]) for r in data).values()) == {2: 256}
    for i, (a, b) in enumerate(zip(data[::2], data[1::2], strict=True)):
        assert a["body"]["input"] == b["body"]["input"]
        assert a["body"]["input"][-1]["content"] == rep.s.canonical(rows[i][0])
        assert ("text" in a["body"]) != ("text" in b["body"])


def test_archive_drift(tmp_path, monkeypatch):
    monkeypatch.setattr(rep, "ROOT", tmp_path)
    rep.prepare()
    assert len(rep.verify()) == 256
    (tmp_path / "design.json").write_text("[]")
    with pytest.raises(ValueError):
        rep.verify()


def test_repetition_distinguished_from_order():
    from evaluation.suite13_replication_score import summarize
    from itertools import product

    gold = {"current": "unknown", "changes": "2"}
    wrong = dict(gold, current="posted")
    answers = {}
    for form, arm, o, t in product(rep.FORMS, rep.ARMS, range(2), range(2)):
        answers[0, form, arm, o, t] = wrong if (o if form == "nested" else t) else gold
    stats = summarize(answers, {0: gold})
    assert stats["cells"]["nested_schema"]["order_change"] == 2
    assert stats["cells"]["nested_schema"]["repeat_change"] == 0
    assert stats["cells"]["flat_free"]["order_change"] == 0
    assert stats["cells"]["flat_free"]["repeat_change"] == 2
    assert stats["cells"]["flat_schema"]["unsupported"] == 2
    assert stats["effects"]["free_flat_minus_nested"]["mean"] == 0
