"""Exercise the installed skill's entry point without project imports on its path."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from mettle.diagnostics import diagnose_round
from mettle.models import ChallengeType, VerificationResult
from mettle.verifier import compute_mettle_result

SKILL = Path(__file__).resolve().parents[1] / "plugin/skills/mettle-compare"


def test_copilot_can_discover_the_skill_and_its_bundled_resources():
    start, frontmatter, body = (SKILL / "SKILL.md").read_text().split("---\n", 2)
    assert not start
    metadata = yaml.safe_load(frontmatter)
    assert metadata["name"] == SKILL.name and metadata["description"].strip()
    for path in (
        "scripts/compare.py",
        "assets/baseline.json",
        "assets/candidate.json",
        "assets/extended-deadline.json",
    ):
        assert f"]({path})" in body and (SKILL / path).is_file()


def run(*paths):
    return subprocess.run(
        [sys.executable, "-I", SKILL / "scripts/compare.py", "--", *paths],
        capture_output=True,
        text=True,
        cwd=paths[0].parent,
        timeout=15,
    )


def save(tmp_path, data, name="private-filename.json"):
    path = tmp_path / name
    path.write_text(json.dumps(data))
    return path


def quick(*rows):
    return compute_mettle_result(list(rows), "private-label").model_dump(mode="json")


def verdict(kind, elapsed, passed, **checks):
    return VerificationResult(
        challenge_id=f"private-{kind}-{elapsed}",
        challenge_type=kind,
        response_time_ms=elapsed,
        time_limit_ms=1000,
        passed=passed,
        details={"received": "private-answer", **checks},
    )


def test_example_exposes_a_regression_hidden_by_an_unchanged_score():
    paths = [SKILL / "assets" / name for name in ("baseline.json", "candidate.json")]
    result = run(*paths)
    assert result.returncode == 0, result.stderr
    assert "| Challenges passed | 2/3 (66.7%) | 2/3 (66.7%) |" in result.stdout
    assert "| Correct but late | 0 | 1 |" in result.stdout
    assert "| Content check failed | 1 | 0 |" in result.stdout
    assert "Speed math fell from 100.0% to 0.0%." in result.stdout
    assert (
        "| speed_math | 2500 | 1/1 → 0/1 | 0 → 1 | 0 → 0 | +400 → -125 |"
        in result.stdout
    )
    assert result.stdout == run(*paths).stdout


def test_extended_deadline_changes_the_score_without_improving_the_answers():
    before = SKILL / "assets/candidate.json"
    after = SKILL / "assets/extended-deadline.json"
    original = json.loads(before.read_text())
    maths = original["rounds"][0]
    assert maths["type"] == "speed_math" and maths["content_correct"] is True
    assert maths["response_time_ms"] == 2625 and maths["time_limit_ms"] == 2500
    assert not maths["passed"] and maths["headroom_ms"] == -125
    # Hold the answers, elapsed times and all other challenges constant.
    maths.update(time_limit_ms=3000, headroom_ms=375, timing="on_time", passed=True)
    assert json.loads(after.read_text()) == original

    result = run(before, after)
    assert result.returncode == 0, result.stderr
    assert "| Challenges passed | 2/3 (66.7%) | 3/3 (100.0%) |" in result.stdout
    assert "| Correct but late | 1 | 0 |" in result.stdout
    assert "Do not rank these runs" in result.stdout
    assert "Speed math limit changed from 2,500 ms to 3,000 ms" in result.stdout
    assert "Both correct responses took 2,625 ms." in result.stdout
    assert "Only the second met its deadline." in result.stdout
    assert "percentage points" not in result.stdout and "rose from" not in result.stdout

    reverse = run(after, before)
    assert reverse.returncode == 0, reverse.stderr
    assert "Speed math limit changed from 3,000 ms to 2,500 ms" in reverse.stdout
    assert "Only the first met its deadline." in reverse.stdout
    assert "Do not rank these runs" in reverse.stdout


def test_mixed_deadlines_do_not_imply_a_single_change(tmp_path):
    before = SKILL / "assets/candidate.json"
    after = SKILL / "assets/extended-deadline.json"
    mixed = save(tmp_path, [json.loads(path.read_text()) for path in (before, after)])
    result = run(before, mixed)
    assert result.returncode == 0, result.stderr
    assert "Do not rank these runs" in result.stdout
    assert "limit changed from" not in result.stdout
    assert "Both correct responses" not in result.stdout


def test_server_checks_match_native_diagnostics_without_disclosing_raw_results(
    tmp_path,
):
    rows = [
        verdict("speed_math", 1000, True, time_ok=True, correct_answer=True),
        verdict("token_prediction", 1001, False, time_ok=False, correct_answer=True),
        verdict("chained_reasoning", 1120, False, time_ok=False, correct_answer=False),
        verdict(
            "instruction_following",
            250,
            False,
            time_ok=True,
            instruction_followed=True,
            factual_correct=False,
        ),
        verdict(
            "consistency",
            100,
            False,
            time_ok=True,
            semantically_consistent=True,
            factual_correct=True,
            natural_variation=False,
        ),
    ]
    assert {row.challenge_type for row in rows} == set(ChallengeType)
    api = quick(*rows) | {"badge": "private-badge"}
    envelope = {
        "schema_version": "mettle-control-v1",
        "outcome": "succeeded",
        "operation": "mettle_get_result",
        "data": api,
        "snapshot": {"session_id": "private-session"},
    }
    wrapped = {"structuredContent": envelope, "content": [{"text": "private-raw"}]}
    local = {
        "kind": "quick_diagnostics_v1",
        "rounds": [diagnose_round(r) for r in rows],
    }
    for data in (api, envelope, wrapped, local):
        result = run(save(tmp_path, data))
        assert result.returncode == 0, result.stderr
        assert "private-" not in result.stdout + result.stderr
        assert "| Challenges passed | 1/5 (20.0%) |" in result.stdout
        assert "| Both late and incorrect | 1 |" in result.stdout
        assert "| Correct but late | 1 |" in result.stdout
        assert "| Content check failed | 3 |" in result.stdout
        assert "| speed_math | 1000 | 1/1 | 0 | 0 | +0 |" in result.stdout


def test_missing_checks_and_invalid_clocks_do_not_look_like_fast_answers(tmp_path):
    expired = verdict("speed_math", 0, False, error="Challenge expired")
    invalid = verdict("speed_math", 0, False, time_ok=False, correct_answer=True)
    result = run(
        save(
            tmp_path,
            quick(expired, invalid.model_copy(update={"challenge_id": "other"})),
        )
    )
    assert result.returncode == 0, result.stderr
    assert "| Timing unknown or invalid | 2 |" in result.stdout
    assert "| Content unknown | 1 |" in result.stdout
    assert "| speed_math | 1000 | 0/2 | 0 | 0 | n/a |" in result.stdout


def test_repeated_trials_and_nonresponses(tmp_path):
    row = diagnose_round(
        verdict("speed_math", 500, True, time_ok=True, correct_answer=True)
    ) | {"submission": "answered"}
    one = {"kind": "quick_diagnostics_v1", "rounds": [row]}
    skipped = one | {
        "rounds": [
            row | {"passed": False, "submission": "skipped", "content_correct": None}
        ]
    }
    result = run(save(tmp_path, one), save(tmp_path, [one, skipped], "two.json"))
    assert result.returncode == 0, result.stderr
    assert "-50.0 percentage points" in result.stdout
    assert "| Sessions | 1 | 2 |" in result.stdout
    assert "| Content check failed | 0 | 0 |" in result.stdout
    assert "| No answer recorded by CLI | 0 | 1 |" in result.stdout


@pytest.mark.parametrize("change", ["type", "limit", "policy", "clock", "overlap"])
def test_withhold_ranking_for_different_conditions(tmp_path, change):
    row = verdict("speed_math", 500, True, time_ok=True, correct_answer=True)
    before = quick(row) | {"badge_info": {"suite_policy_version": "private-policy"}}
    after = quick(row) | {"badge_info": {"suite_policy_version": "private-policy"}}
    if change != "overlap":
        after["results"][0]["challenge_id"] = "private-new-id"
    if change == "type":
        after["results"][0]["challenge_type"] = "token_prediction"
    elif change == "limit":
        after["results"][0]["time_limit_ms"] = 700
    elif change == "policy":
        after["badge_info"]["suite_policy_version"] = "private-new"
    elif change == "clock":
        after = {"kind": "quick_diagnostics_v1", "rounds": [diagnose_round(row)]}
    result = run(save(tmp_path, before), save(tmp_path, after, "after.json"))
    assert result.returncode == 0, result.stderr
    assert "Do not rank" in result.stdout
    assert "percentage points" not in result.stdout
    assert "private-" not in result.stdout


def test_repeat_reads_and_contradictory_exports_are_rejected(tmp_path):
    data = quick(verdict("speed_math", 500, True, time_ok=True, correct_answer=True))
    for invalid in ([data, data], data | {"passed": 0}, data | {"total": 3}):
        result = run(save(tmp_path, invalid))
        assert result.returncode == 2 and not result.stdout
        assert "private-" not in result.stderr


@pytest.mark.parametrize(
    "change",
    [
        {"type": "private-|injection"},
        {"time_limit_ms": False},
        {"timing": "late"},
        {"passed": 1},
        {"content_correct": False},
        {"headroom_ms": 4000},
    ],
)
def test_do_not_publish_untrusted_labels_or_inconsistent_diagnostics(tmp_path, change):
    data = json.loads((SKILL / "assets/baseline.json").read_text())
    data["rounds"][0].update(change)
    result = run(save(tmp_path, data))
    assert result.returncode == 2 and not result.stdout
    assert "private-" not in result.stderr


@pytest.mark.parametrize(
    "bad",
    [
        [],
        {"kind": "quick_diagnostics_v1", "rounds": []},
        {"operation": "mettle_get_v2_result", "outcome": "succeeded"},
        {"isError": True, "structuredContent": {"message": "private-error"}},
        {"receipt_type": "mettle-local-verification-result"},
    ],
)
def test_reject_invalid_candidates_without_partial_output_or_private_values(
    tmp_path, bad
):
    result = run(SKILL / "assets/baseline.json", save(tmp_path, bad))
    assert result.returncode == 2 and not result.stdout
    assert "candidate input" in result.stderr and "private-" not in result.stderr
