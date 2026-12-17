from collections import Counter, defaultdict
from itertools import product
from unittest.mock import patch
import json
import pytest
from evaluation import suite13_hard as h, suite13_hard_score as scorer


def test_factorial_oracle():
    rows = h.panels()
    assert len(set(h.s.digest(p) for p, _, _ in rows)) == 220
    assert all(scorer.solve(p) == key for p, key, _ in rows)
    assert all(
        set(key) == set(p["options"])
        and all(v in p["options"][k] for k, v in key.items())
        for p, key, _ in rows
    )
    assert Counter(p["stage"] for p, _, f in rows if not f.get("control")) == dict(
        reconsider=64, arbitrate=64, reconcile=64
    )
    assert {
        (f["board"], f["advice"], f["prior"]) for _, _, f in rows if "prior" in f
    } == set(product(range(4), repeat=3))
    assert all(p in h.PACKETS for p, _, f in rows if f.get("control"))


def test_regimes_and_orders():
    groups = defaultdict(list)
    for p, answer, f in h.panels():
        if "regime" in f:
            groups[f["board"], f["regime"]].append(answer)
    for board in range(4):
        for mode in ("majority", "minority", "echo", "split"):
            a = groups[board, mode]
            assert len(a) == 4 and all(item == a[0] for item in a)
        assert groups[board, "echo"] == groups[board, "split"]
        assert groups[board, "echo"][0]["ruling"] == "hold"
        assert {groups[board, r][0]["ruling"] for r in ("minority", "majority")} == {
            "allow",
            "deny",
        }


def test_no_lookahead():
    histories = defaultdict(dict)
    for p, g, f in h.panels():
        if "cut" in f:
            histories[f["history"]][f["cut"]] = (p["data"], g)
    for steps in histories.values():
        for i, (d, g) in steps.items():
            assert all(r[0] <= i for r in d["receipts"])
            assert not d["seal"] or i == 3
            assert g["previous"] == steps[max(0, i - 1)][1]["current"]
            assert g["opening"] == steps[0][1]["current"]
        assert steps[2][1]["current"] == "unknown"
    assert sum(v[3][1]["current"] == "unknown" for v in histories.values()) == 8


def test_treatment_and_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(h, "ROOT", tmp_path)
    monkeypatch.setattr(scorer, "ROOT", tmp_path)
    h.prepare()
    rows = h.panels()
    ps = [p for p, _, _ in rows]
    for name in ("astra", "opus-native"):
        with patch.multiple(h.api, BASE=tmp_path, PACKETS=ps, subset=lambda: ps):
            requests = h.api.requests(name, False)["requests"]
            assert len(requests) == 440
            for a, b in zip(requests[::2], requests[1::2]):
                field = "messages" if name == "opus-native" else "input"
                assert a["body"][field] == b["body"][field]
                assert a["body"] != b["body"]
    (tmp_path / "q4.json").write_text(json.dumps(dict(packets=h.s.digest(ps))))
    for arm in ("free", "schema"):
        with (tmp_path / f"q4-{arm}.jsonl").open("w") as f:
            for p, g, _ in rows:
                print(
                    json.dumps(
                        [
                            h.s.digest(p),
                            p["stage"],
                            g if arm == "schema" else "decline",
                            "00" * 32,
                        ]
                    ),
                    file=f,
                )
    d = scorer.score("q4", rows)
    assert d["reconcile"]["declined_to_correct"] == 64
    assert d["all_orders"]["schema_correct"] == 16
    assert d["all_cuts"]["free_correct"] == 0
    (tmp_path / "q4-schema.jsonl").write_text("")
    with pytest.raises(ValueError):
        scorer.score("q4", rows)
