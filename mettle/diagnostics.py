"""Privacy-minimal diagnostics for native Quick verdicts. Never a scoring input."""

from .models import ChallengeType, VerificationResult

_CONTENT_CHECKS = {
    ChallengeType.SPEED_MATH: ("correct_answer",),
    ChallengeType.CHAINED_REASONING: ("correct_answer",),
    ChallengeType.TOKEN_PREDICTION: ("correct_answer",),
    ChallengeType.INSTRUCTION_FOLLOWING: ("instruction_followed", "factual_correct"),
    ChallengeType.CONSISTENCY: (
        "semantically_consistent",
        "factual_correct",
        "natural_variation",
    ),
}


def diagnose_round(result: VerificationResult) -> dict[str, object]:
    """Project one trusted verifier result without returning its ID or answer.

    Missing checks (including expired tasks) stay unknown. An invalid clock
    reading can be stored as zero by the verifier, so require both signals.
    """
    details = result.details
    checks = [details.get(key) for key in _CONTENT_CHECKS[result.challenge_type]]
    content = all(checks) if all(type(v) is bool for v in checks) else None
    elapsed, limit = result.response_time_ms, result.time_limit_ms
    time_ok = details.get("time_ok")
    if type(time_ok) is not bool:
        timing = "unknown"
    elif elapsed < 0 or limit <= 0 or time_ok != (elapsed <= limit):
        timing = "invalid"
    else:
        timing = "on_time" if time_ok else "late"
    measured = elapsed if timing in ("on_time", "late") else None
    return {
        "type": result.challenge_type.value,
        "passed": result.passed,
        "content_correct": content,
        "timing": timing,
        "response_time_ms": measured,
        "time_limit_ms": limit,
        "headroom_ms": limit - measured if measured is not None else None,
    }
