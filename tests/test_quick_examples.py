"""Run interactive examples with local responses only."""

import importlib
import json
import shutil
import subprocess
from pathlib import Path

import httpx
import pytest

from mettle.challenger import generate_challenge
from mettle.models import ChallengeType, Difficulty

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def challenges():
    cases = [
        generate_challenge(kind, level).sanitized().model_dump(mode="json")
        for level in Difficulty
        for kind in ChallengeType
    ]
    cases.append({**cases[0], "prompt": "x" * 59 + "🧩\nKeep this line."})
    return cases


def responses(cases):
    yield {
        "session_id": "test",
        "session_token": "local",
        "total_challenges": len(cases),
        "current_challenge": cases[0],
    }
    for next_case in [*cases[1:], None]:
        yield {"result": {"passed": False}, "next_challenge": next_case}
    yield {"verified": False, "pass_rate": 0}


def assert_complete(output, cases):
    for case in cases:
        assert f"Time limit: {case['time_limit_ms']} ms\n{case['prompt']}\n" in output


def test_python_display(challenges, capsys, monkeypatch):
    python_example = importlib.import_module("examples.python_example")
    replies = responses(challenges)
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=next(replies)))
    client = httpx.Client(transport=transport)
    monkeypatch.setattr(python_example.httpx, "Client", lambda **_: client)
    monkeypatch.setattr("builtins.input", lambda _: "example")
    python_example.verify_agent("test")
    assert_complete(capsys.readouterr().out, challenges)


@pytest.mark.skipif(not shutil.which("node"), reason="requires Node.js")
def test_javascript_display(challenges):
    script = """
    const replies = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
    global.fetch = async () => ({ok: true, json: async () => replies.shift()});
    const {verifyAgent} = require('./examples/javascript_example.js');
    verifyAgent('test', 'basic', async () => 'example');
    """
    result = subprocess.run(
        ["node", "-e", script],
        cwd=ROOT,
        input=json.dumps(list(responses(challenges))),
        text=True,
        capture_output=True,
        check=True,
    )
    assert_complete(result.stdout, challenges)


@pytest.mark.skipif(not shutil.which("rustc"), reason="requires rustc")
def test_rust_display(challenges, tmp_path):
    """Compile the example's display block without its network dependencies."""
    source = (ROOT / "examples/rust_example.rs").read_text()
    loop = source.split("while let Some(challenge) = current_challenge {", 1)[1]
    display = loop.split('print!("  Response: ");', 1)[0]
    fixture = """
    struct Challenge { challenge_type: String, prompt: String, time_limit_ms: u32 }
    fn main() {
        let mut fields = std::env::args().skip(1);
        let challenge = Challenge {
            challenge_type: fields.next().unwrap(),
            prompt: fields.next().unwrap(),
            time_limit_ms: fields.next().unwrap().parse().unwrap(),
        };
        let challenge_num = 1;
        let total = 1;
    """
    binary = tmp_path / "display"
    subprocess.run(
        ["rustc", "--edition=2021", "-o", str(binary), "-"],
        input=fixture + display + "\n}",
        text=True,
        check=True,
    )
    for case in challenges:
        output = subprocess.check_output(
            [str(binary), case["type"], case["prompt"], str(case["time_limit_ms"])],
            text=True,
        )
        assert_complete(output, [case])
