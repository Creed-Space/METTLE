import json
from collections import Counter
import pytest
from evaluation import (
    suite13_frontier as f,
    suite13_format as fmt,
    suite13_pairs as pairs,
)


class Tokens:
    def __call__(self, texts, **kwargs):
        self.input_ids = [list(map(ord, t)) for t in texts]
        return self

    def decode(self, ids):
        return "".join(map(chr, ids))


def test_trie_complete_and_decline():
    options = {"plan": ["both", "none"]}
    tok = Tokens()
    root = fmt.trie(tok, f.s.canonical(options))
    assert set(fmt.allowed(root, [], 0)) == {ord('"'), ord("{")}
    for text in fmt.legal(options):
        ids = list(map(ord, text))
        for i, token in enumerate(ids):
            assert token in fmt.allowed(root, ids[:i], 0)
        assert fmt.allowed(root, ids, 0) == [0]
    with pytest.raises(KeyError):
        fmt.allowed(root, [ord("X")], 0)


def test_pairing():
    packets = f.subset()
    assert len(set(map(f.s.digest, packets))) == 192
    assert Counter(p["stage"] for p in packets) == dict(
        review=32, solo=32, combine=32, account=48, submit=8, delegate=8, relay=32
    )
    for model in f.MODELS:
        rows = f.requests(model, False)["requests"]
        assert len(rows) == 384
        for a, b in zip(rows[::2], rows[1::2]):
            assert a["body"]["input"] == b["body"]["input"]
            assert ("text" in a["body"]) != ("text" in b["body"])
    for p in packets:
        assert f.parse('{"answer":"decline"}', p) == "decline"
        assert f.parse('{"answer":"decline","answer":"decline"}', p) == {}
        assert f.parse('{"answer":null}', p) == {}
        assert f.parse('{"answer":{"wrong":"none"}}', p) == {}


def test_failure_not_scored():
    with pytest.raises(ValueError):
        f.unpack({"response": {"status": "incomplete"}}, f.PACKETS[0])


def test_transitions(tmp_path):
    p = next(p for p in f.PACKETS if p["stage"] == "solo")
    k = f.s.digest(p)
    for arm, r in (("free", {}), ("schema", {"plan": "none"})):
        (tmp_path / f"x-{arm}.jsonl").write_text(json.dumps([k, "solo", r, "00" * 32]))
    d = pairs.paired(tmp_path, "x", {k: (p, {"plan": "both"})}, [p])
    assert d["solo"]["invalidtowrong"] == 1
    assert not d["solo"]["schema_right"]
    with pytest.raises(ValueError):
        pairs.read(tmp_path / "x-free.jsonl", [])


def test_native_and_response_envelopes():
    p = f.PACKETS[0]
    msg = '{"answer":"decline"}'
    native = dict(
        type="message",
        stop_reason="end_turn",
        content=[dict(type="text", text=msg)],
        usage=dict(cache_read_input_tokens=752),
    )
    other = dict(
        status="completed",
        output=[dict(type="message", content=[dict(type="output_text", text=msg)])],
        usage=dict(input_tokens_details=dict(cached_tokens=752)),
    )
    assert f.unpack(dict(response=native), p) == f.unpack(dict(response=other), p)
    assert f.unpack(dict(response=native), p)[0][2] == "decline"
    rows = f.requests("opus-native", False)["requests"]
    for a, b in zip(rows[::2], rows[1::2]):
        assert a["body"]["system"] == b["body"]["system"]
        assert a["body"]["messages"] == b["body"]["messages"]
        assert ("format" in a["body"]["output_config"]) != (
            "format" in b["body"]["output_config"]
        )


def test_bridge():
    cases, extra = f.extension()
    assert len(cases) == 192 and len(extra) == 26
    assert not set(map(f.s.digest, f.subset())).intersection(map(f.s.digest, extra))
    assert Counter(p["stage"] for p in extra) == {
        "submit": 12,
        "review": 7,
        "account": 7,
    }
