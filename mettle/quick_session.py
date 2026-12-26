"""Quick screening transitions shared by the memory and Redis adapters."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from .models import (
    BadgeInfo,
    Challenge,
    MettleResult,
    MettleSession,
    VerificationResult,
)
from .verifier import compute_mettle_result, verify_response


@dataclass(frozen=True)
class AnswerTransition:
    result: VerificationResult
    challenge: Challenge
    next_challenge: Challenge | None
    final_result: MettleResult | None
    challenges_remaining: int


def session_result(session: MettleSession) -> MettleResult:
    result = compute_mettle_result(session.results, session.entity_id)
    if session.completed_at is not None:
        result.issued_at = session.completed_at
    return result


def issue_prompt(session: MettleSession) -> float:
    """Arm only the prompt being disclosed. Session expiry remains independent."""
    challenge = session.challenges[len(session.results)]
    lifetime = challenge.expires_at - challenge.issued_at
    started = time.time()
    challenge.issued_at = datetime.fromtimestamp(started, timezone.utc)
    challenge.expires_at = challenge.issued_at + lifetime
    session.opened = True
    return started


def elapsed_ms(start: float, end: float) -> int:
    # Subtract the original clock readings before rounding. Converting just
    # one endpoint to a datetime first can add a microsecond at the cutoff.
    # Round partial milliseconds up so 400.001 ms never passes a 400 ms limit.
    delta = round((end - start) * 1_000_000)
    return (delta + 999) // 1000 if delta >= 0 else -1


def remaining_ms(challenge: Challenge) -> int:
    elapsed = elapsed_ms(challenge.issued_at.timestamp(), time.time())
    return max(0, challenge.time_limit_ms - max(0, elapsed))


def apply_answer(
    session: MettleSession, answer: str, issued_at: float, received_at: float
) -> AnswerTransition:
    """Grade one authorized, ordered submission. The caller commits the transition."""
    challenge = session.challenges[len(session.results)]
    received = datetime.fromtimestamp(received_at, timezone.utc)
    result = verify_response(
        challenge, answer, elapsed_ms(issued_at, received_at), received_at=received
    )
    session.results.append(result)
    remaining = len(session.challenges) - len(session.results)
    if remaining:
        return AnswerTransition(
            result, challenge, session.challenges[len(session.results)], None, remaining
        )
    session.completed = True
    session.completed_at = received
    return terminal_transition(session)


def terminal_transition(session: MettleSession) -> AnswerTransition:
    return AnswerTransition(
        session.results[-1], session.challenges[-1], None, session_result(session), 0
    )


def stored_utc(value: datetime | str) -> datetime:
    moment = datetime.fromisoformat(value) if isinstance(value, str) else value
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def restore_terminal(session: MettleSession, stored: dict[str, Any]) -> None:
    """Adopt a complete durable decision only for this exact live session."""
    prompts = stored["challenges"]
    results = [VerificationResult.model_validate(item) for item in stored["results"]]
    completed_at = stored_utc(stored["completed_at"])
    badge = (
        BadgeInfo.model_validate(stored["badge_info"]) if stored["badge_info"] else None
    )
    if (
        stored["completed"] is not True
        or stored["session_id"] != session.session_id
        or stored["access_token_hash"] != session.access_token_hash
        or stored["entity_id"] != session.entity_id
        or stored["difficulty"] != session.difficulty.value
        or stored_utc(stored["created_at"]) != session.started_at
        or completed_at < session.started_at
        or len(results) != len(session.challenges)
        or len(prompts) != len(results)
        or results[: len(session.results)] != session.results
        or any(
            prompt["id"] != result.challenge_id
            or result.challenge_id != challenge.id
            or prompt["type"] != result.challenge_type
            or result.challenge_type != challenge.type
            or prompt["time_limit_ms"] != result.time_limit_ms
            or result.time_limit_ms != challenge.time_limit_ms
            or prompt.get("suite_policy_version") != session.suite_policy_version
            for prompt, result, challenge in zip(prompts, results, session.challenges)
        )
        or (
            badge is not None
            and (
                # Pre-transition sessions kept the policy on the badge only.
                badge.suite_policy_version
                != (session.suite_policy_version or "2026-08-14")
                or not compute_mettle_result(results, session.entity_id).verified
            )
        )
    ):
        raise ValueError("Inconsistent terminal session")
    session.results = results
    session.completed = True
    session.completed_at = completed_at
    session.badge_info = badge
