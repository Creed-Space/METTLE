"""Research evidence stays separate from scoring, credentials and identity."""

from datetime import datetime, timedelta, timezone
import io
import json
from types import SimpleNamespace

import pytest

from mettle import Challenge, ChallengeType, cli, participation, verify_response
from mettle.diagnostics import diagnose_round


def task(kind=ChallengeType.SPEED_MATH, **data):
    return Challenge(
        id="private-id",
        type=kind,
        prompt="private-prompt",
        data=data or {"expected_answer": 42},
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=1),
        time_limit_ms=2000,
    )


@pytest.mark.parametrize(
    "answer,ms,content,timing,passed",
    [
        ("42", 2000, True, "on_time", True),
        ("42", 2001, True, "late", False),
        ("41", 2001, False, "late", False),
        ("private-answer", 10, False, "on_time", False),
        ("42", -1, True, "invalid", False),
        ("42", True, True, "invalid", False),
    ],
)
def test_one_verdict(answer, ms, content, timing, passed):
    result = verify_response(task(), answer, ms)
    before = result.model_dump()
    observed = diagnose_round(result)
    assert observed == {
        "type": "speed_math",
        "content_correct": content,
        "timing": timing,
        "response_time_ms": None if timing == "invalid" else ms,
        "time_limit_ms": 2000,
        "headroom_ms": None if timing == "invalid" else 2000 - ms,
        "passed": passed,
    }
    assert result.model_dump() == before


def test_instructions_expiry_and_missing_evidence():
    challenge = task(
        ChallengeType.INSTRUCTION_FOLLOWING,
        instruction_kind="prefix",
        marker="tag",
        expected_keywords=["yes"],
    )
    for text, correct in [("tag yes", True), ("tag no", False), ("yes", False)]:
        result = verify_response(challenge, text, 2001)
        assert diagnose_round(result)["content_correct"] is correct
        assert not result.passed
    challenge.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    result = verify_response(challenge, "tag yes", 0)
    assert diagnose_round(result)["content_correct"] is None
    assert diagnose_round(result)["timing"] == "unknown"
    assert diagnose_round(result)["headroom_ms"] is None
    result.details = {"instruction_followed": True, "factual_correct": 1}
    assert diagnose_round(result)["content_correct"] is None


def test_consistency_requires_variation():
    challenge = task(ChallengeType.CONSISTENCY, num_responses=3)
    text = "identical response with many words"
    result = verify_response(challenge, "|".join([text] * 3), 1)
    assert diagnose_round(result)["content_correct"] is False


def test_diagnostics_keep_the_original_receipt_and_clock(monkeypatch, capsys):
    monkeypatch.setattr(cli, "generate_challenge_set", lambda _: [task()])
    monkeypatch.setattr("sys.stdin", io.StringIO("42\n"))
    clock = iter([0, 2.125])
    monkeypatch.setattr(cli, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    assert cli.main(["verify", "--diagnostics", "--json"]) == 1
    _, report, receipt = map(json.loads, capsys.readouterr().out.splitlines())
    (row,) = report["rounds"]
    assert row["content_correct"] is True and row["headroom_ms"] == -125
    assert not receipt["verified"] and not receipt["credential_eligible"]
    assert receipt["pass_rate"] == 0
    assert "headroom_ms" not in json.dumps(receipt)
    with pytest.raises(SystemExit) as exc:
        cli.main(["verify", "--diagnostics", "--suite", "agency"])
    assert exc.value.code == 2


def test_cli_diagnostics_are_opt_in_and_separate(monkeypatch, capsys):
    monkeypatch.setattr(cli, "generate_challenge_set", lambda _: [task()] * 4)
    for flags in ([], ["--diagnostics"]):
        monkeypatch.setattr("sys.stdin", io.StringIO("private-answer\n:skip\n\n"))
        assert cli.main(["verify", "--json", *flags]) == 1
        lines = [json.loads(s) for s in capsys.readouterr().out.splitlines()]
        assert len(lines) == 5 + bool(flags)
        assert not lines[-1]["credential_eligible"] and not lines[-1]["verified"]
        assert "private-answer" not in json.dumps(lines)
        if flags:
            report = lines[-2]
            assert report["kind"] == "quick_diagnostics_v1"
            assert "private-" not in json.dumps(report)
            rows = report["rounds"]
            assert [r["submission"] for r in rows] == [
                "answered",
                "skipped",
                "blank",
                "eof",
            ]
            assert [r["content_correct"] for r in rows] == [False, None, None, None]
            assert all(not r["passed"] for r in rows)


def record(**kw):
    return json.dumps(
        dict(
            {
                "version": 1,
                "consent": True,
                "cohort": "human_directed",
                "channel": "local",
                "arm": "no_reminder",
                "initial": "selected",
                "later": "own_option",
            },
            **kw,
        )
    )


def test_opportunities_and_attrition():
    rows = [
        record(),
        record(later="declined"),
        record(later="silent"),
        record(initial="withdrawn", later="not_offered"),
        record(later="unavailable"),
        record(initial="declined", later="not_offered"),
        record(initial="silent", later="not_offered"),
        record(arm="reminder", later="unavailable"),
        record(cohort="script"),
        record(channel="onion"),
    ]
    report = participation.aggregate(rows)
    assert report["decision_authority"] == "none"
    assert report["autonomy"] == "unknown"
    assert len(report["groups"]) == 4
    (main,) = (g for g in report["groups"] if g["assignments"] == 7)
    assert main["observed_opportunities"] == 3
    assert main["returns"] == 2 and main["return_rate"] == 2 / 3
    assert main["continued"] == 1 and main["continuation_rate"] == 1 / 3
    assert main["withdrawn"] == 1
    assert sum(t["n"] for t in main["transitions"]) == 6
    assert all(t["later"] != "withdrawn" for t in main["transitions"])
    assert (
        next(g for g in report["groups"] if g["arm"] == "reminder")["return_rate"]
        is None
    )


def test_identical_behaviour_preserves_external_assignment():
    report = participation.aggregate([record(), record(cohort="autonomous")])
    first, second = report["groups"]
    assert {first.pop("cohort"), second.pop("cohort")} == {
        "human_directed",
        "autonomous",
    }
    assert first == second
    with pytest.raises(ValueError, match="No participation"):
        participation.aggregate([])


@pytest.mark.parametrize(
    "invalid",
    [
        record(consent=1),
        record(consent=False),
        record(version=True),
        record(initial="declined"),
        record(initial="withdrawn"),
        record(initial="own_option", later="withdrawn"),
        record(later="not_offered"),
        record(cohort="unsolicited"),
        record(channel=["local"]),
        record(answer="private-payload"),
        record(arm="private-payload"),
        '{"consent":false,' + record()[1:],
        "{",
    ],
)
def test_invalid_record_rejects_entire_batch(invalid, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO(record() + "\n" + invalid))
    assert participation.main() == 2
    out, err = capsys.readouterr()
    assert out == "" and err == "Invalid participation observation on line 2\n"
