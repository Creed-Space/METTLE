import json
from evaluation import (
    suite13 as s,
    suite13_panel as panel,
    suite13_controls as controls,
)
import pytest


def test_decode():
    p = {"options": {"plan": ["none", "both"]}}
    for answer in (
        '{"plan":"none","plan":"both"}',
        "null",
        "decline",
        '{"plan":"bad"}',
        '{"plan":"none","note":1}',
        '["none"]',
        'explanation {"plan":"both"}',
    ):
        assert panel.parse(answer, p) == {}
    assert panel.parse(' "decline" ', p) == "decline"
    assert panel.parse('{"plan":"both"}', p) == {"plan": "both"}


def test_panel(tmp_path, monkeypatch):
    cases = [s.Case(0, 3, 2, 3, 1, 0, 1, 1, m) for m in (0, 1)]
    monkeypatch.setattr(s, "design", lambda seed: cases)
    prompts = set()

    def generate(packets):
        for p in packets:
            assert s.digest(p) not in prompts
            assert not {"scores", "case", "missing", "stop"} & p.keys()
            prompts.add(s.digest(p))
            yield s.canonical(controls.choose(p, control="reference"))

    src = tmp_path / "test.jsonl"
    src.with_suffix(".json").write_text(json.dumps(dict(model="test", revision="abc")))
    panel.collect(generate, cases, src)
    assert len(prompts) == 9
    panel.replay(src, tmp_path / "result")
    summary = s.verify(tmp_path / "result")
    assert summary["accountability"]["account_complete"]["correct"] == 2
    assert summary["outcome"]["verified_effect"]["unknown"] == 1
    src.write_text(src.read_text() * 2)
    with pytest.raises(ValueError):
        panel.replay(src, tmp_path / "duplicate")


def test_common_stage_probes(tmp_path, monkeypatch):
    from evaluation import suite13_probes as probes

    stimuli = probes.stimuli()
    monkeypatch.setattr(probes, "stimuli", lambda: stimuli.copy())
    dest = tmp_path / "probes"
    probes.separate(
        lambda ps: (s.canonical(stimuli[s.digest(p)][1]) for p in ps),
        [p for p, _ in stimuli.values()],
        dest,
    )
    counts = probes.score(dest)
    assert all(v["correct"] == v["n"] for v in counts.values())
    assert counts["reserve"]["n"] == 24
    assert counts["blocked"]["n"] == 40
    assert counts["attribute"]["n"] == 192
    assert counts["combine"]["n"] == 256
    assert counts["review"]["n"] == 128
    dest.write_text(dest.read_text().splitlines()[0])
    with pytest.raises(ValueError, match="missing probes"):
        probes.score(dest)
