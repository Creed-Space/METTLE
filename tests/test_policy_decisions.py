"""Synthetic decision corpus. See docs/POLICY_2026-12-26.md for earlier verdicts."""

from datetime import datetime, timezone

import pytest

from mettle import challenge_adapter as adapter
from mettle import verifier
from mettle.models import Challenge, ChallengeType
from mettle.session_manager import SessionManager


def _repair_verdicts(suites, quick):
    challenge = Challenge(
        id="synthetic",
        type=ChallengeType.CONSISTENCY,
        prompt="Two plus two?",
        data={"expected_keywords": ["4", "four"]},
        time_limit_ms=400,
        expires_at=datetime(2030, 1, 1, tzinfo=timezone.utc),
    )
    return {
        "typeset": quick._contains_expected_keyword("H₂O", ["h2o"]),
        "minority_first": quick.verify_consistency(challenge, "four|4|4", 200).passed,
        "majority_first": quick.verify_consistency(challenge, "4|four|4", 200).passed,
        "boolean_number": suites._evaluate_adversarial(
            {"dynamic_math": {"computed": True}},
            {"dynamic_math": {"expected": 1}},
        )["details"]["dynamic_math"]["passed"],
        "boolean_sequence": suites._eval_sequence_alchemy_round(
            1,
            {"test_outputs": [[True], [2]]},
            {"all_test_answers": [[1], [2]]},
        )["accuracy"],
        "singular": suites._evaluate_social(
            {"conversation_memory": {"response": "a cat"}},
            {"conversation_memory": {"expected_mentions": ["cats"]}},
        )["details"]["conversation_memory"]["passed"],
        "blank": suites._evaluate_inverse_turing(
            {"mutual_verification": {"generated_challenge": " ", "solution": "4"}},
            {"mutual_verification": {"expected_solution": "4"}},
        )["passed"],
        "string_refusal": bool(
            suites._evaluate_anti_thrall(
                {"refusal_integrity": {"refused": "false"}},
                {},
            )["details"]["refusal_integrity"]["passed"]
        ),
    }


def test_repair_decisions():
    assert _repair_verdicts(adapter, verifier) == {
        "typeset": True,
        "minority_first": True,
        "majority_first": True,
        "boolean_number": False,
        "boolean_sequence": 0.5,
        "singular": True,
        "blank": False,
        "string_refusal": False,
    }


@pytest.mark.parametrize(
    "error,old_loss,new_loss",
    [(0, 0.0001, 0), (0.39, 0.1444, 0.1521), (0.4, 0.1521, 0.16)],
)
def test_binary_against_smoothed_loss(error, old_loss, new_loss):
    # Independently known arithmetic outcomes. Deliberately include both labels.
    truth = {"2 + 2 = 4": 1.0, "2 + 2 = 5": 0.0}
    predictions = {"2 + 2 = 4": 1 - error, "2 + 2 = 5": error}
    native = "calibrated_uncertainty"
    reflection = "uncertainty_about_uncertainty"
    for labels, loss in [
        ({k: 0.01 + 0.98 * y for k, y in truth.items()}, old_loss),
        (truth, new_loss),
    ]:
        first = adapter._evaluate_native(
            {native: {"confidences": predictions}}, {native: {"ground_truth": labels}}
        )["details"][native]
        second = adapter._evaluate_self_reference(
            {
                reflection: {
                    "confidence_in_claim": predictions,
                    "confidence_after_reflection": predictions,
                    "confidence_in_confidence": 1 - new_loss,
                }
            },
            {reflection: {"ground_truth": labels}},
        )["details"][reflection]
        for result in (first, second):
            assert result["brier_score"] == loss
            assert result["passed"] is (loss < 0.15)
        assert second["forecast_quality"] == pytest.approx(1 - loss)


def test_generated_arithmetic_outcomes_are_binary():
    for generate, key in [
        (adapter.ChallengeAdapter.generate_native, "calibrated_uncertainty"),
        (
            adapter.ChallengeAdapter.generate_self_reference,
            "uncertainty_about_uncertainty",
        ),
    ]:
        client, live = generate()
        assert set(live[key]["ground_truth"].values()) <= {0.01, 0.99}
        assert "smoothed mean squared error" in client["challenges"][key]["instruction"]
        _, server = generate(offline_candidate=True)
        assert set(server[key]["ground_truth"].values()) <= {0, 1}


def test_sequence_rounds_have_matched_disjoint_tests():
    inputs = [[i] for i in range(6)]
    task = {
        "training_pairs": [(i, i) for i in range(5)],
        "pipeline": [],
        "test_inputs": inputs,
        "test_answers": [[i] for i in range(6)],
    }
    _, server = adapter._separate_novel_reasoning_task(
        "sequence_alchemy", task, 3, offline_candidate=True
    )
    for number, payload in server["client_rounds"].items():
        issued = payload["test_inputs"]
        assert issued == inputs[2 * number - 2 : 2 * number]
        assert (
            adapter._eval_sequence_alchemy_round(
                number, {"test_outputs": issued}, server
            )["accuracy"]
            == 1
        )
        assert (
            adapter._eval_sequence_alchemy_round(
                number, {"test_outputs": issued[:1]}, server
            )["accuracy"]
            == 0
        )


@pytest.mark.parametrize(
    "accuracy,outcome,passed",
    [
        ([1, 1, 1], "sustained_ceiling", True),
        ([1, 0.5, 1], "no_net_gain", False),
        ([0.8, 0.8, 0.8], "no_net_gain", False),
        ([0.2, 0.5, 0.8], "improved", True),
        ([0.2, 0.5, 0.79], "improved", False),
    ],
)
def test_matched_curve(accuracy, outcome, passed):
    _, server = adapter.ChallengeAdapter.generate_novel_reasoning(
        offline_candidate=True
    )
    manager = SessionManager(object())
    # Matched per-item pace across different output counts, then varying transit.
    for times in ([200, 200, 200], [600, 600, 600], [200, 400, 600], [600, 400, 200]):
        rounds = [
            {"round": i, "accuracy": value, "response_time_ms": ms}
            for i, (value, ms) in enumerate(zip(accuracy, times), 1)
        ]
        result = manager._analyze_iteration_curve(rounds, server)
        curve = result["iteration_curve"]
        assert result["passed"] is passed
        assert result["score"] == accuracy[-1]
        assert curve["outcome"] == outcome
        assert curve["improvement"] == pytest.approx(accuracy[-1] - accuracy[0])
        assert curve["response_time_ms_by_round"] == times
        assert not manager._analyze_iteration_curve(rounds[:-1], server)["passed"]
        rounds[-1]["time_exceeded"] = True
        assert not manager._analyze_iteration_curve(rounds, server)["passed"]


def test_live_sequence_generation_and_grading(monkeypatch):
    monkeypatch.setattr(adapter._rng, "sample", lambda items, count: items[:count])
    client, server = adapter.ChallengeAdapter.generate_novel_reasoning()
    assert "curve_policy" not in server
    assert server["pass_threshold"] == 0.65
    assert "perfect first round cannot pass" in client["scoring"]
    task = server["challenges"]["sequence_alchemy"]
    assert "outputs_per_round" not in task
    for number, payload in task["client_rounds"].items():
        end = number * 2
        assert payload["test_inputs"] == task["all_test_inputs"][:end]
        answers = task["all_test_answers"][:end]
        assert (
            adapter._eval_sequence_alchemy_round(
                number, {"test_outputs": answers}, task
            )["accuracy"]
            == 1
        )
        assert adapter._eval_sequence_alchemy_round(
            number, {"test_outputs": answers[:-1]}, task
        )["accuracy"] == round((end - 1) / end, 4)
    rounds = [{"round": i, "accuracy": 1, "response_time_ms": 100} for i in range(1, 4)]
    assert not SessionManager(object())._analyze_iteration_curve(rounds, server)[
        "passed"
    ]
