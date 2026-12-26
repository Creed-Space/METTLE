"""Session manager for METTLE API.

Handles session lifecycle, Redis storage, timing enforcement, and rate limiting.
Sessions follow the state machine: CREATED -> CHALLENGES_GENERATED -> IN_PROGRESS -> COMPLETED/EXPIRED/CANCELLED
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import secrets
import time
from contextlib import asynccontextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

from mettle.api_models import (
    GOVERNANCE_SUITE,
    MULTI_ROUND_SUITE,
    SUITE_NAMES,
    SessionStatus,
)
from mettle.challenge_adapter import ChallengeAdapter
from mettle.continuity import (
    CONTINUITY_ANSWER_KEY,
    attach_continuity_challenge,
    reattach_continuity_challenge,
    retire_continuity_secret,
    verify_continuity_answer,
)
from mettle.app_config import settings
from mettle.llm_challenges import is_available as llm_available
from mettle.protocol import SUITE_POLICY_VERSION
from mettle.presence import (
    advance_session_presence,
    issuer_signed_session_presence,
    new_session_presence,
    verify_holder_signature,
    verify_submission_proof,
)

LLM_DYNAMIC_SUITE = "llm-dynamic"

logger = logging.getLogger(__name__)

# TTLs in seconds
ACTIVE_SESSION_TTL = 300  # 5 minutes
# How long a session that used its whole budget stays readable as expired.
EXPIRY_GRACE = 60
# During this second the session appears expired, but keep answers available
# for requests already received on time and still passing authorization.
EXPIRY_SETTLEMENT_DELAY = 1.0
COMPLETED_SESSION_TTL = 3600  # 1 hour
RATE_LIMIT_WINDOW = 3600  # 1 hour

# Rate limits
MAX_ACTIVE_SESSIONS_PER_USER = 5
MAX_SESSIONS_PER_HOUR = 100
SESSION_LOCK_TTL = 30
PRESENTATION_CHALLENGE_TTL = 60
MAX_PRESENTATION_CHALLENGES_PER_MINUTE = 60

_OPEN_STATUSES = frozenset(
    {
        SessionStatus.CREATED.value,
        SessionStatus.CHALLENGES_GENERATED.value,
        SessionStatus.IN_PROGRESS.value,
    }
)


class SessionRateLimitError(ValueError):
    """Session creation quota exceeded, with an HTTP retry hint."""

    def __init__(self, message: str, retry_after: int) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class SessionNotFoundError(ValueError):
    """Raised when a session cannot be found or has expired."""


class SessionForbiddenError(PermissionError):
    """Raised when a caller attempts to access a session owned by another user."""


class SessionPolicyError(ValueError):
    """An unfinished session cannot be scored by this issuer version."""


class SessionBusyError(ValueError):
    """Raised when another request currently holds the session's transition lock."""


_RATE_RESERVATION_SCRIPT = """
local now = tonumber(ARGV[6])
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now)
local active_count = redis.call('ZCARD', KEYS[1])
if active_count >= tonumber(ARGV[2]) then return -1 end
local hourly_count = tonumber(redis.call('GET', KEYS[2]) or '0')
if hourly_count >= tonumber(ARGV[3]) then return -2 end
redis.call('ZADD', KEYS[1], now + tonumber(ARGV[4]), ARGV[1])
if redis.call('TTL', KEYS[1]) < tonumber(ARGV[4]) then
  redis.call('EXPIRE', KEYS[1], tonumber(ARGV[4]))
end
hourly_count = redis.call('INCR', KEYS[2])
if hourly_count == 1 then
  redis.call('EXPIRE', KEYS[2], tonumber(ARGV[5]))
end
return hourly_count
"""

_LOCK_RELEASE_SCRIPT = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
  return redis.call('DEL', KEYS[1])
end
return 0
"""

_LOCK_REFRESH_SCRIPT = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
  return redis.call('EXPIRE', KEYS[1], tonumber(ARGV[2]))
end
return 0
"""

# Checks the lock and writes in one step, so a request that lost its lock can never
# overwrite the one that took it.
_LOCKED_WRITE_SCRIPT = """
if redis.call('GET', KEYS[2]) ~= ARGV[1] then
  return 0
end
redis.call('SET', KEYS[1], ARGV[2], 'EX', tonumber(ARGV[3]))
return 1
"""

# The session lock that the current request holds, if any.
_held_lock_token: ContextVar[str | None] = ContextVar(
    "mettle_held_lock_token", default=None
)

_RATE_RESERVATION_RELEASE_SCRIPT = """
local removed = redis.call('ZREM', KEYS[1], ARGV[1])
if removed == 1 then
  local hourly_count = tonumber(redis.call('GET', KEYS[2]) or '0')
  if hourly_count > 0 then redis.call('DECR', KEYS[2]) end
end
return removed
"""

_PRESENTATION_RATE_SCRIPT = """
local count = redis.call('INCR', KEYS[1])
if count == 1 then redis.call('EXPIRE', KEYS[1], tonumber(ARGV[1])) end
return count
"""


def _key(session_id: str, suffix: str = "") -> str:
    """Build a Redis key."""
    base = f"{settings.redis_namespace}:session:{session_id}"
    return f"{base}:{suffix}" if suffix else base


def _rate_key(user_id: str, kind: str) -> str:
    return f"{settings.redis_namespace}:rate:{user_id}:{kind}"


def _presentation_key(challenge_id: str) -> str:
    return f"{settings.redis_namespace}:presentation:{challenge_id}"


def _presentation_rate_key(user_id: str) -> str:
    minute = int(time.time() // 60)
    return f"{settings.redis_namespace}:presentation-rate:{user_id}:{minute}"


def _active_session_lifetime(time_budget_ms: Any) -> int:
    """Seconds an active session lives: ACTIVE_SESSION_TTL, or its budget and grace if longer.

    Without the grace, the record would vanish in the instant its budget ended,
    and its owner would read "not found" instead of "expired".
    """
    try:
        budget_s = math.ceil(float(time_budget_ms) / 1000)
    except (TypeError, ValueError, OverflowError):
        budget_s = 0
    return max(ACTIVE_SESSION_TTL, budget_s + EXPIRY_GRACE)


def _compute_session_elapsed_ms(
    session: dict[str, Any], *, now: float | None = None
) -> int:
    """Compute elapsed milliseconds, frozen once a session reaches a terminal state."""
    start_time = session.get("start_time")
    if not start_time:
        return 0
    end_ts: float | None = None
    if session.get("status") in (
        SessionStatus.COMPLETED.value,
        SessionStatus.CANCELLED.value,
        SessionStatus.EXPIRED.value,
    ):
        raw_ended = session.get("ended_at")
        if isinstance(raw_ended, (int, float)):
            end_ts = float(raw_ended)
        else:
            completed_at = session.get("completed_at")
            if isinstance(completed_at, str):
                try:
                    end_ts = datetime.fromisoformat(completed_at).timestamp()
                except ValueError:
                    end_ts = None
    if end_ts is None:
        end_ts = time.time() if now is None else now
    return max(0, int((end_ts - float(start_time)) * 1000))


def session_deadline(session: dict[str, Any]) -> datetime | None:
    """The scoring cutoff is independent of storage expiry."""
    budget = session.get("time_budget_ms")
    if budget is None or "start_time" not in session:
        return None
    return datetime.fromtimestamp(
        float(session["start_time"]) + budget / 1000, tz=timezone.utc
    )


def public_status(
    session: dict[str, Any],
    presence: dict[str, Any] | None,
    current_challenge: dict[str, Any] | None,
    *,
    now: float | None = None,
) -> dict[str, Any]:
    """Allowlist status fields. Never expose stored answers or private Presence state."""
    now = time.time() if now is None else now
    return {
        "session_id": session["session_id"],
        "status": session["status"],
        "suites": session["suites"],
        "created_at": session["created_at"],
        "expires_at": session["expires_at"],
        "current_round": session.get("current_round"),
        "suites_completed": session.get("suites_completed", []),
        "presence": presence,
        "elapsed_ms": _compute_session_elapsed_ms(session, now=now),
        "time_budget_ms": session.get("time_budget_ms"),
        "current_challenge": current_challenge,
        "suite_policy_version": session.get("suite_policy_version"),
        "server_time": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
        "deadline_at": session_deadline(session),
    }


class SessionManager:
    """Manages METTLE verification sessions backed by Redis."""

    def __init__(self, redis_client: Any) -> None:
        self.redis = redis_client

    # ---- Session Lifecycle ----

    async def create_session(
        self,
        user_id: str,
        suites: list[str],
        difficulty: str = "standard",
        entity_id: str | None = None,
        vcp_token: str | None = None,
        presence: dict[str, Any] | None = None,
        allow_third_party_llm: bool = False,
    ) -> tuple[str, dict[str, Any], dict[str, Any]]:
        """Create a new verification session.

        Returns (session_id, client_challenges, session_metadata).
        Raises ValueError on rate limit or invalid suites.
        """
        # Reject malformed or unavailable suite requests before reserving quota.
        # Otherwise five invalid requests can occupy every active-session slot.
        resolved_suites = self._resolve_suites(
            suites, allow_third_party_llm=allow_third_party_llm
        )
        if LLM_DYNAMIC_SUITE in resolved_suites and not llm_available():
            raise ValueError(
                "llm-dynamic is unavailable: the hosted service holds no model key. "
                "Select a supported deterministic suite."
            )

        # Reserve both active and hourly quota atomically before doing expensive
        # challenge generation. Concurrent requests cannot all pass a separate
        # check and increment later. Any generation/storage failure releases the
        # reservation below.
        session_id = secrets.token_urlsafe(32)
        # The quota slot lives exactly as long as the session it reserves.
        session_ttl = _active_session_lifetime(
            self._time_budget_ms(resolved_suites, difficulty)
        )
        reserved_at = time.time()
        await self._reserve_rate_limits(user_id, session_id, session_ttl)

        try:
            return await self._create_reserved_session(
                user_id=user_id,
                session_id=session_id,
                reserved_at=reserved_at,
                resolved_suites=resolved_suites,
                difficulty=difficulty,
                entity_id=entity_id,
                vcp_token=vcp_token,
                presence_registration=presence,
                third_party_llm_acknowledged=allow_third_party_llm,
            )
        except BaseException:
            # Cancellation is a control-flow BaseException. Shield the cleanup
            # so an abandoned generator cannot retain active or hourly quota.
            await asyncio.shield(self._release_rate_reservation(user_id, session_id))
            raise

    async def _create_reserved_session(
        self,
        *,
        user_id: str,
        session_id: str,
        reserved_at: float,
        resolved_suites: list[str],
        difficulty: str,
        entity_id: str | None,
        vcp_token: str | None,
        presence_registration: dict[str, Any] | None,
        third_party_llm_acknowledged: bool,
    ) -> tuple[str, dict[str, Any], dict[str, Any]]:
        """Generate and persist a session after its Redis quota reservation."""
        # Generate challenges for each suite
        client_challenges: dict[str, Any] = {}
        server_answers: dict[str, Any] = {}

        generators: dict[str, Any] = {
            "adversarial": ChallengeAdapter.generate_adversarial,
            "native": ChallengeAdapter.generate_native,
            "self-reference": ChallengeAdapter.generate_self_reference,
            "social": ChallengeAdapter.generate_social,
            "inverse-turing": ChallengeAdapter.generate_inverse_turing,
            "anti-thrall": ChallengeAdapter.generate_anti_thrall,
            "agency": ChallengeAdapter.generate_agency,
            "counter-coaching": ChallengeAdapter.generate_counter_coaching,
            "intent-provenance": ChallengeAdapter.generate_intent_provenance,
        }

        # Track async suites that need await
        llm_dynamic_pending = False

        for suite in resolved_suites:
            if suite == LLM_DYNAMIC_SUITE:
                llm_dynamic_pending = True
                continue
            elif suite == MULTI_ROUND_SUITE:
                client, server = ChallengeAdapter.generate_novel_reasoning(difficulty)
            elif suite == GOVERNANCE_SUITE:
                client, server = ChallengeAdapter.generate_governance()
            elif suite == "intent-provenance" and vcp_token is not None:
                client, server = ChallengeAdapter.generate_intent_provenance(
                    vcp_token=vcp_token
                )
            else:
                gen = generators.get(suite)
                if gen is None:
                    raise ValueError(f"Unknown suite: {suite}")
                client, server = gen()
            client_challenges[suite] = client
            server_answers[suite] = server

        # Generate LLM-dynamic challenges (async -- requires await)
        if llm_dynamic_pending:
            from mettle.llm_challenges import generate_llm_challenges

            client, server = await generate_llm_challenges()
            client_challenges[LLM_DYNAMIC_SUITE] = client
            server_answers[LLM_DYNAMIC_SUITE] = server

        time_budget_ms = self._time_budget_ms(resolved_suites, difficulty)

        presence_state = None
        issued_client_challenges = client_challenges
        if presence_registration is not None:
            presence_state = new_session_presence(
                session_id=session_id,
                public_key_pem=presence_registration["public_key_pem"],
                audience=presence_registration["audience"],
            )
            first_suite = resolved_suites[0]
            presence_state["client_challenges"] = client_challenges
            presence_state["current_action"] = (
                "round:1"
                if first_suite == MULTI_ROUND_SUITE
                else f"suite:{first_suite}"
            )
            issued_client_challenges = {
                first_suite: attach_continuity_challenge(
                    presence_state,
                    presence_state["current_action"],
                    client_challenges[first_suite],
                )
            }
            # Fail before persistence if the issuer cannot authenticate the
            # initial holder state.
            issuer_signed_session_presence(
                presence_state,
                session_id=session_id,
            )

        # Generation consumes the reservation but leaves the response budget intact.
        issued_at = time.time()
        now = datetime.fromtimestamp(issued_at, tz=timezone.utc)
        lifetime = _active_session_lifetime(time_budget_ms)
        session_ttl = lifetime - max(0, int(issued_at - reserved_at))
        if session_ttl <= math.ceil(time_budget_ms / 1000):
            raise SessionBusyError(
                "Generation exhausted the reservation. Start a new session."
            )
        expires_at = datetime.fromtimestamp(reserved_at + lifetime, tz=timezone.utc)

        session_meta = {
            "session_id": session_id,
            "user_id": user_id,
            "entity_id": entity_id,
            "vcp_token": vcp_token,
            "suites": resolved_suites,
            "difficulty": difficulty,
            "status": SessionStatus.CHALLENGES_GENERATED.value,
            "suite_policy_version": SUITE_POLICY_VERSION,
            "created_at": now.isoformat(),
            "expires_at": expires_at.isoformat(),
            "time_budget_ms": time_budget_ms,
            # The wall-clock budget begins when the server issues challenges,
            # not when the caller chooses to submit its first answer.
            "start_time": issued_at,
            # Each novel-reasoning response is timed from the previous round
            # boundary. Using cumulative session age here would force later
            # rounds to look slower and make an AI acceleration signature
            # impossible through the real API.
            "round_started_at": issued_at,
            "current_round": 0,
            "suites_completed": [],
            "suite_results": {},
            "round_data": [],
            "presence": presence_state,
            "third_party_llm_acknowledged_at": (
                now.isoformat()
                if LLM_DYNAMIC_SUITE in resolved_suites and third_party_llm_acknowledged
                else None
            ),
        }

        # Store in Redis
        pipe = self.redis.pipeline()
        pipe.setex(_key(session_id), session_ttl, json.dumps(session_meta))
        pipe.setex(_key(session_id, "answers"), session_ttl, json.dumps(server_answers))
        await pipe.execute()

        return session_id, issued_client_challenges, session_meta

    async def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Get session metadata."""
        raw = await self.redis.get(_key(session_id))
        if raw is None:
            return None
        return json.loads(raw)

    async def get_session_answers(self, session_id: str) -> dict[str, Any] | None:
        """Get server-side answers for a session."""
        raw = await self.redis.get(_key(session_id, "answers"))
        if raw is None:
            return None
        return json.loads(raw)

    async def _owned_session(
        self, session_id: str, user_id: str | None
    ) -> dict[str, Any]:
        """Load a session for its owner. ``None`` skips the owner check.

        Every change calls this twice: first to turn a stranger away before they can
        hold the owner's lock, then again for the state that the lock protects.
        """
        session = await self.get_session(session_id)
        if session is None:
            raise SessionNotFoundError("Session not found")
        if user_id is not None and session.get("user_id") != user_id:
            raise SessionForbiddenError("Not your session")
        return session

    async def cancel_session(self, session_id: str, user_id: str) -> bool:
        """Cancel a session. Returns False if not found or wrong user."""
        try:
            await self._owned_session(session_id, user_id)
            async with self._session_lock(session_id):
                return await self._cancel_session(session_id, user_id)
        except (SessionNotFoundError, SessionForbiddenError):
            return False

    async def _cancel_session(self, session_id: str, user_id: str) -> bool:
        session = await self._owned_session(session_id, user_id)
        if session["status"] in (
            SessionStatus.COMPLETED.value,
            SessionStatus.CANCELLED.value,
            SessionStatus.EXPIRED.value,
        ):
            return False

        session["status"] = SessionStatus.CANCELLED.value
        session["ended_at"] = time.time()
        await self._write_session(session_id, session, COMPLETED_SESSION_TTL)
        await self._delete_session_answers(session_id)
        await self._remove_active_session(user_id, session_id)
        return True

    # ---- Single-Shot Verification ----

    async def verify_single_shot(
        self,
        session_id: str,
        suite: str,
        answers: dict[str, Any],
        presence_proof: dict[str, Any] | None = None,
        *,
        expected_user_id: str | None = None,
        received_at: float | None = None,
    ) -> dict[str, Any]:
        """Verify answers for a single-shot suite.

        Returns evaluation results. Raises ValueError on invalid state.
        """
        received_at = time.time() if received_at is None else received_at
        await self._owned_session(session_id, expected_user_id)
        async with self._session_lock(session_id):
            return await self._verify_single_shot(
                session_id,
                suite,
                answers,
                presence_proof,
                expected_user_id=expected_user_id,
                received_at=received_at,
            )

    async def _verify_single_shot(
        self,
        session_id: str,
        suite: str,
        answers: dict[str, Any],
        presence_proof: dict[str, Any] | None = None,
        *,
        expected_user_id: str | None = None,
        received_at: float,
    ) -> dict[str, Any]:
        session = await self._owned_session(session_id, expected_user_id)

        if session["status"] not in (
            SessionStatus.CHALLENGES_GENERATED.value,
            SessionStatus.IN_PROGRESS.value,
        ):
            raise ValueError(f"Session not in verifiable state: {session['status']}")

        await self._check_submission_time(session, received_at)

        if suite not in session["suites"]:
            raise ValueError(f"Suite '{suite}' not in this session")

        if suite in session["suites_completed"]:
            raise ValueError(f"Suite '{suite}' already completed")

        if suite == MULTI_ROUND_SUITE:
            raise ValueError("Novel reasoning requires multi-round endpoint")

        session["status"] = SessionStatus.IN_PROGRESS.value
        presence_message = verify_submission_proof(
            presence=session.get("presence"),
            proof=presence_proof,
            session_id=session_id,
            action=f"suite:{suite}",
            answers=answers,
        )
        verify_continuity_answer(session.get("presence"), f"suite:{suite}", answers)
        evaluation_answers = dict(answers)
        evaluation_answers.pop(CONTINUITY_ANSWER_KEY, None)

        # Get server answers and evaluate
        server_answers = await self.get_session_answers(session_id)
        if server_answers is None:
            raise ValueError("Session answers expired")

        suite_server = server_answers.get(suite, {})

        # LLM-dynamic suite requires async evaluation
        if suite == LLM_DYNAMIC_SUITE:
            from mettle.llm_challenges import evaluate_llm_challenges

            elapsed_ms = max(
                0,
                int((received_at - float(session["start_time"])) * 1000),
            )
            # Avoid starting a provider request after the external evaluation cutoff.
            await self._enforce_time_budget(session)
            result = await evaluate_llm_challenges(
                evaluation_answers, suite_server, response_time_ms=elapsed_ms
            )
            # External evaluation time belongs to the same authoritative session
            # budget. A result that returns after the deadline must not be stored
            # as a pass or become credential evidence.
            await self._enforce_time_budget(session)
            result["credential_eligible"] = False
        else:
            result = ChallengeAdapter.evaluate_single_shot(
                suite, evaluation_answers, suite_server
            )

        # Update session
        session["suites_completed"].append(suite)
        session["suite_results"][suite] = result

        # In multi-suite sessions that include Suite 10 (novel-reasoning),
        # reset Suite 10's standalone clock after earlier single-shot suites
        # complete so prior suite latency does not fail Suite 10's 20-45s budget.
        if (
            MULTI_ROUND_SUITE in session["suites"]
            and session.get("current_round", 0) == 0
            and not session.get("presence")
        ):
            suite_finished_at = time.time()
            session["novel_started_at"] = suite_finished_at
            session["round_started_at"] = suite_finished_at

        # Check if all suites completed
        completed = set(session["suites_completed"]) == set(session["suites"])
        if completed:
            now_dt = datetime.now(tz=timezone.utc)
            session["status"] = SessionStatus.COMPLETED.value
            session["completed_at"] = now_dt.isoformat()
            session["ended_at"] = session["last_received_at"]
            ttl = COMPLETED_SESSION_TTL
        else:
            ttl = self._remaining_active_ttl(session)

        if presence_message is not None:
            if presence_proof is None:
                raise RuntimeError("Verified presence proof unexpectedly missing")
            advance_session_presence(
                presence=session["presence"],
                message=presence_message,
                signature=presence_proof["signature"],
                action=f"suite:{suite}",
            )

        next_challenge = (
            self._advance_presence_suite(session) if session.get("presence") else None
        )

        response_presence = issuer_signed_session_presence(
            session.get("presence"),
            session_id=session_id,
            completed=session["status"] == SessionStatus.COMPLETED.value,
        )
        if next_challenge:
            session["action_issued_at"] = time.time()
            if MULTI_ROUND_SUITE in next_challenge:
                session["novel_started_at"] = session["round_started_at"] = session[
                    "action_issued_at"
                ]
        await self._write_session(session_id, session, ttl)
        if completed:
            # Persistence is the authority for completion. Release quota and
            # purge server-side answers only after it succeeds, so a signer or
            # Redis failure leaves the active reservation conservatively intact.
            await self._delete_session_answers(session_id)
            await self._remove_active_session(session["user_id"], session_id)
        response = dict(result)
        response["presence"] = response_presence
        response["next_challenge"] = next_challenge
        response["snapshot"] = public_status(session, response_presence, next_challenge)
        return response

    # ---- Multi-Round (Suite 10) ----

    async def submit_round_answer(
        self,
        session_id: str,
        round_num: int,
        answers: dict[str, Any],
        presence_proof: dict[str, Any] | None = None,
        *,
        expected_user_id: str | None = None,
        received_at: float | None = None,
    ) -> dict[str, Any]:
        """Submit answers for a multi-round challenge round.

        Returns round evaluation with feedback. Raises ValueError on invalid state.
        """
        received_at = time.time() if received_at is None else received_at
        await self._owned_session(session_id, expected_user_id)
        async with self._session_lock(session_id):
            return await self._submit_round_answer(
                session_id,
                round_num,
                answers,
                presence_proof,
                expected_user_id=expected_user_id,
                received_at=received_at,
            )

    async def _submit_round_answer(
        self,
        session_id: str,
        round_num: int,
        answers: dict[str, Any],
        presence_proof: dict[str, Any] | None = None,
        *,
        expected_user_id: str | None = None,
        received_at: float,
    ) -> dict[str, Any]:
        session = await self._owned_session(session_id, expected_user_id)

        if MULTI_ROUND_SUITE not in session["suites"]:
            raise ValueError("Session does not include novel-reasoning suite")

        if session["status"] not in (
            SessionStatus.CHALLENGES_GENERATED.value,
            SessionStatus.IN_PROGRESS.value,
        ):
            raise ValueError(f"Session not in answerable state: {session['status']}")

        await self._check_submission_time(session, received_at)
        if MULTI_ROUND_SUITE in session["suites_completed"]:
            raise ValueError("Novel reasoning already completed")

        expected_round = session["current_round"] + 1
        if round_num != expected_round:
            raise ValueError(f"Expected round {expected_round}, got {round_num}")

        session["status"] = SessionStatus.IN_PROGRESS.value
        presence_message = verify_submission_proof(
            presence=session.get("presence"),
            proof=presence_proof,
            session_id=session_id,
            action=f"round:{round_num}",
            answers=answers,
        )
        verify_continuity_answer(session.get("presence"), f"round:{round_num}", answers)
        evaluation_answers = dict(answers)
        evaluation_answers.pop(CONTINUITY_ANSWER_KEY, None)

        # Server-side timing enforcement. Measure Suite 10 against its own
        # start boundary (when issued in Presence mode or after prior suites in
        # multi-suite sessions), while `_enforce_time_budget` still caps the
        # overall session wall clock. Record each round's duration for curve
        # analysis rather than cumulative session age.
        answered_at = received_at
        novel_started_at = float(
            session.get("novel_started_at") or session["start_time"]
        )
        round_started_at = float(session.get("round_started_at", novel_started_at))
        if answered_at < round_started_at:
            raise ValueError("Answer received before round issuance")
        round_response_ms = (answered_at - round_started_at) * 1000

        server_answers = await self.get_session_answers(session_id)
        if server_answers is None:
            raise ValueError("Session answers expired")

        novel_server = server_answers.get(MULTI_ROUND_SUITE, {})
        time_budget_ms = novel_server.get("time_budget_s", 30) * 1000
        num_rounds = novel_server.get("num_rounds", 3)

        suite_deadline = novel_started_at + time_budget_ms / 1000
        time_exceeded = answered_at > suite_deadline

        # Evaluate each challenge for this round
        round_results: dict[str, Any] = {}
        all_errors: list[str] = []
        total_accuracy = 0.0
        num_challenges = 0

        challenge_answers = evaluation_answers.get("challenges", evaluation_answers)
        if not isinstance(challenge_answers, dict) or any(
            not isinstance(value, dict) for value in challenge_answers.values()
        ):
            raise ValueError("Round challenge answers must be objects")
        expected_challenges = set(novel_server.get("challenges", {}))
        if set(challenge_answers) != expected_challenges:
            missing = sorted(expected_challenges - set(challenge_answers))
            unexpected = sorted(set(challenge_answers) - expected_challenges)
            raise ValueError(
                "Round answers must cover the complete issued challenge set; "
                f"missing={missing}, unexpected={unexpected}"
            )
        for challenge_name, challenge_answers_data in challenge_answers.items():
            result = ChallengeAdapter.evaluate_novel_round(
                challenge_name, round_num, challenge_answers_data, novel_server
            )
            round_results[challenge_name] = result
            all_errors.extend(result.get("errors", []))
            total_accuracy += result.get("accuracy", 0.0)
            num_challenges += 1

        avg_accuracy = total_accuracy / num_challenges if num_challenges > 0 else 0.0

        # Record round data
        round_record = {
            "round": round_num,
            "response_time_ms": round(round_response_ms, 1),
            "accuracy": round(avg_accuracy, 4),
            "time_exceeded": time_exceeded,
            "results": round_results,
        }
        session["round_data"].append(round_record)
        session["current_round"] = round_num

        # Build feedback
        is_final_round = round_num >= num_rounds
        feedback: dict[str, Any] = {
            "accuracy": round(avg_accuracy, 4),
            "challenge_feedback": round_results,
        }

        # Determine next round data
        next_round_data = None
        if not is_final_round:
            next_round_data = self._novel_round_payload(novel_server, round_num + 1)

        if is_final_round:
            # Analyze iteration curve
            curve_result = self._analyze_iteration_curve(
                session["round_data"], novel_server
            )
            if any(rd.get("time_exceeded", False) for rd in session["round_data"]):
                curve_result["passed"] = False
                curve_result["details"]["time_exceeded"] = True
            session["suite_results"][MULTI_ROUND_SUITE] = curve_result
            session["suites_completed"].append(MULTI_ROUND_SUITE)

            # Check if all suites completed
            if set(session["suites_completed"]) == set(session["suites"]):
                now_dt = datetime.now(tz=timezone.utc)
                session["status"] = SessionStatus.COMPLETED.value
                session["completed_at"] = now_dt.isoformat()
                session["ended_at"] = session["last_received_at"]

        if presence_message is not None:
            if presence_proof is None:
                raise RuntimeError("Verified presence proof unexpectedly missing")
            advance_session_presence(
                presence=session["presence"],
                message=presence_message,
                signature=presence_proof["signature"],
                action=f"round:{round_num}",
            )
        next_challenge = None
        if session.get("presence"):
            if is_final_round:
                next_challenge = self._advance_presence_suite(session)
            else:
                session["presence"]["current_action"] = f"round:{round_num + 1}"
                if next_round_data is None:
                    raise RuntimeError("Next novel-reasoning round data is missing")
                next_round_data = attach_continuity_challenge(
                    session["presence"],
                    session["presence"]["current_action"],
                    next_round_data,
                )
        response_presence = issuer_signed_session_presence(
            session.get("presence"),
            session_id=session_id,
            completed=session["status"] == SessionStatus.COMPLETED.value,
        )
        if session["status"] == SessionStatus.COMPLETED.value:
            ttl = COMPLETED_SESSION_TTL
        else:
            issued_at = time.time()
            ttl = self._remaining_active_ttl(session, now=issued_at)
            if next_round_data is not None:
                session["round_started_at"] = issued_at
            elif next_challenge:
                session["action_issued_at"] = issued_at
        await self._write_session(session_id, session, ttl)
        if session["status"] == SessionStatus.COMPLETED.value:
            # Keep the reservation if any presence or persistence step fails.
            # A later ZREM failure can only overcount, which is the safe side of
            # the active-session quota invariant.
            await self._delete_session_answers(session_id)
            await self._remove_active_session(session["user_id"], session_id)

        # Grade by receipt, but report what remains after grading and persistence.
        dispatched_at = time.time()
        deadline = min(
            suite_deadline, session["start_time"] + session["time_budget_ms"] / 1000
        )
        time_remaining_ms = max(0, int((deadline - dispatched_at) * 1000))
        return {
            "snapshot": public_status(
                session,
                response_presence,
                {MULTI_ROUND_SUITE: next_round_data}
                if response_presence and next_round_data
                else next_challenge,
                now=dispatched_at,
            ),
            "round_num": round_num,
            "accuracy": round(avg_accuracy, 4),
            "errors": all_errors[:10],
            "feedback": feedback,
            "time_remaining_ms": time_remaining_ms,
            "next_round_data": next_round_data,
            "presence": response_presence,
            "next_challenge": next_challenge,
        }

    async def get_round_feedback(
        self,
        session_id: str,
        round_num: int,
        *,
        session: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Get feedback for a completed round.

        The latest round of an open session also carries ``next_round_data``, so
        an owner whose submission response was lost can still see the prompt it
        was issued. Its clock keeps running; nothing is reissued.
        """
        if session is None:
            session = await self.get_session(session_id)
        if session is None:
            return None

        for rd in session.get("round_data", []):
            if rd["round"] == round_num:
                return {
                    **rd,
                    "next_round_data": await self._outstanding_round(
                        session, round_num
                    ),
                }
        return None

    async def outstanding_challenge(
        self, session: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Repeat the one challenge an open Presence session is waiting on.

        Presence sessions disclose their challenges one at a time, so a lost
        response would otherwise hide the next. Nothing is reissued or re-timed.
        """
        presence = session.get("presence")
        if not presence or session["status"] not in _OPEN_STATUSES:
            return None
        action = str(presence["current_action"])
        kind, _, name = action.partition(":")
        if kind == "round" and name != "1":
            payload = await self._outstanding_round(session, int(name) - 1)
            return None if payload is None else {MULTI_ROUND_SUITE: payload}
        suite = MULTI_ROUND_SUITE if kind == "round" else name
        return {
            suite: reattach_continuity_challenge(
                presence, action, presence["client_challenges"][suite]
            )
        }

    async def _outstanding_round(
        self, session: dict[str, Any], round_num: int
    ) -> dict[str, Any] | None:
        """Rebuild the already-issued round after ``round_num``, if it is live."""
        if (
            session["status"] not in _OPEN_STATUSES
            or round_num != session.get("current_round")
            or MULTI_ROUND_SUITE in session.get("suites_completed", [])
        ):
            return None
        server_answers = await self.get_session_answers(session["session_id"]) or {}
        novel_server = server_answers.get(MULTI_ROUND_SUITE)
        if not novel_server:
            return None
        payload = self._novel_round_payload(novel_server, round_num + 1)
        if session.get("presence"):
            return reattach_continuity_challenge(
                session["presence"], f"round:{round_num + 1}", payload
            )
        return payload

    # ---- Results ----

    async def get_result(
        self,
        session_id: str,
        *,
        session: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Get final results for a session. Returns None if not completed."""
        if session is None:
            session = await self.get_session(session_id)
        if session is None:
            return None

        if session["status"] != SessionStatus.COMPLETED.value:
            return None

        elapsed_ms = _compute_session_elapsed_ms(session)

        # Check overall pass
        results = session.get("suite_results", {})
        all_passed = (
            all(r.get("passed", False) for r in results.values()) if results else False
        )

        # Extract iteration curve if novel reasoning was run
        iteration_curve = None
        novel_result = results.get(MULTI_ROUND_SUITE)
        if novel_result:
            iteration_curve = novel_result.get("iteration_curve")

        return {
            "session_id": session_id,
            "status": session["status"],
            "suite_policy_version": session.get("suite_policy_version"),
            "suites_completed": session["suites_completed"],
            "results": results,
            "overall_passed": all_passed,
            "iteration_curve": iteration_curve,
            "elapsed_ms": elapsed_ms,
            "completed_at": session.get("completed_at"),
            "presence": issuer_signed_session_presence(
                session.get("presence"), session_id=session_id, completed=True
            ),
        }

    async def get_cached_credential(self, session_id: str) -> dict[str, Any] | None:
        """Return the one durable credential envelope already issued for a session."""
        raw = await self.redis.get(_key(session_id, "credential"))
        return None if raw is None else json.loads(raw)

    async def cache_credential_once(
        self, session_id: str, credential: dict[str, Any]
    ) -> dict[str, Any]:
        """Persist one winning credential across retries and concurrent workers."""
        key = _key(session_id, "credential")
        encoded = json.dumps(credential, separators=(",", ":"), sort_keys=True)
        set_if_absent = getattr(self.redis, "set", None)
        if callable(set_if_absent):
            created = await set_if_absent(
                key, encoded, ex=COMPLETED_SESSION_TTL, nx=True
            )
            if not created:
                winner = await self.redis.get(key)
                if winner is None:
                    raise RuntimeError("Credential issuance race lost without a winner")
                return json.loads(winner)
        else:
            # Lightweight test fakes lack SET NX. Router-level tests are serial,
            # while production Redis always takes the atomic branch above.
            existing = await self.redis.get(key)
            if existing is not None:
                return json.loads(existing)
            await self.redis.setex(key, COMPLETED_SESSION_TTL, encoded)
        return credential

    # ---- Credential Presentation ----

    @staticmethod
    def _advance_presence_suite(session: dict[str, Any]) -> dict[str, Any] | None:
        """Issue only the next suite challenge in a Presence session."""
        presence = session["presence"]
        if session["status"] == SessionStatus.COMPLETED.value:
            presence["current_action"] = None
            retire_continuity_secret(presence)
            return None
        completed = set(session["suites_completed"])
        for suite in session["suites"]:
            if suite in completed:
                continue
            presence["current_action"] = (
                f"round:{session.get('current_round', 0) + 1}"
                if suite == MULTI_ROUND_SUITE
                else f"suite:{suite}"
            )
            return {
                suite: attach_continuity_challenge(
                    presence,
                    presence["current_action"],
                    presence["client_challenges"][suite],
                )
            }
        raise RuntimeError("Presence session has no challenge left to issue")

    async def create_presentation_challenge(
        self,
        *,
        verifier_user_id: str,
        credential_jti: str,
        audience: str,
    ) -> dict[str, Any]:
        """Persist a fresh verifier-owned proof-of-possession challenge."""
        rate_key = _presentation_rate_key(verifier_user_id)
        eval_fn = getattr(self.redis, "eval", None)
        if callable(eval_fn):
            count = int(await eval_fn(_PRESENTATION_RATE_SCRIPT, 1, rate_key, 60))
        else:
            count = int(await self.redis.incr(rate_key))
            if count == 1:
                await self.redis.expire(rate_key, 60)
        if count > MAX_PRESENTATION_CHALLENGES_PER_MINUTE:
            raise SessionRateLimitError(
                "Presentation challenge rate limit exceeded", 60
            )

        challenge_id = secrets.token_urlsafe(32)
        expires_at = datetime.fromtimestamp(
            time.time() + PRESENTATION_CHALLENGE_TTL, tz=timezone.utc
        ).isoformat()
        challenge = {
            "challenge_id": challenge_id,
            "nonce": secrets.token_urlsafe(32),
            "audience": audience,
            "credential_jti": credential_jti,
            "verifier_user_id": verifier_user_id,
            "expires_at": expires_at,
        }
        await self.redis.setex(
            _presentation_key(challenge_id),
            PRESENTATION_CHALLENGE_TTL,
            json.dumps(challenge),
        )
        return challenge

    async def verify_presentation(
        self,
        *,
        verifier_user_id: str,
        challenge_id: str,
        credential_jti: str,
        audience: str,
        public_key_pem: str,
        holder_signature: str,
    ) -> dict[str, Any]:
        """Verify and atomically consume one live presentation challenge."""
        async with self._session_lock(f"presentation:{challenge_id}"):
            raw = await self.redis.get(_presentation_key(challenge_id))
            if raw is None:
                raise ValueError("Presentation challenge expired or already used")
            challenge = json.loads(raw)
            if challenge.get("verifier_user_id") != verifier_user_id:
                raise ValueError("Presentation challenge belongs to another verifier")
            if challenge.get("credential_jti") != credential_jti:
                raise ValueError("Credential does not match presentation challenge")
            if challenge.get("audience") != audience:
                raise ValueError(
                    "Credential audience does not match presentation challenge"
                )
            verify_holder_signature(
                public_key_pem=public_key_pem,
                signature=holder_signature,
                challenge=challenge,
            )
            delete = getattr(self.redis, "delete", None)
            if not callable(delete):
                raise RuntimeError(
                    "Redis client cannot consume presentation challenges"
                )
            # Redis says how many keys it removed. That decides which request was
            # first, even if a long pause let this one outlive its lock.
            if not await delete(_presentation_key(challenge_id)):
                raise ValueError("Presentation challenge expired or already used")
            return challenge

    # ---- Iteration Curve Analysis ----

    def _analyze_iteration_curve(
        self,
        round_data: list[dict[str, Any]],
        server_answers: dict[str, Any],
    ) -> dict[str, Any]:
        """Analyze the iteration improvement curve as a behavioral signal."""
        from scripts.engine import IterationCurveAnalyzer

        expected_rounds = int(server_answers.get("num_rounds", len(round_data)))
        complete_rounds = (
            expected_rounds > 0
            and len(round_data) == expected_rounds
            and [rd.get("round") for rd in round_data]
            == list(range(1, expected_rounds + 1))
        )
        final_accuracy = (
            float(round_data[-1].get("accuracy", 0.0)) if round_data else 0.0
        )
        final_threshold = float(server_answers.get("final_accuracy_threshold", 0.8))
        final_accuracy_met = final_accuracy >= final_threshold
        if server_answers.get("curve_policy") == "matched_outputs":
            curve = IterationCurveAnalyzer.matched_curve(round_data)
            within_budget = not any(rd.get("time_exceeded") for rd in round_data)
            return {
                "passed": complete_rounds
                and within_budget
                and final_accuracy_met
                and curve["outcome"] in {"improved", "sustained_ceiling"},
                "score": round(final_accuracy, 4),
                "iteration_curve": curve,
                "round_data": round_data,
                "details": {
                    "signature": curve["outcome"],
                    "complete_rounds": complete_rounds,
                    "final_accuracy": round(final_accuracy, 4),
                    "final_accuracy_threshold": final_threshold,
                    "final_accuracy_met": final_accuracy_met,
                    "time_exceeded": not within_budget,
                },
                "credential_eligible": True,
            }

        # Historical unversioned curve fixtures retain their original interpretation.
        # Format round data for the analyzer
        analyzer_rounds = []
        for idx, rd in enumerate(round_data):
            prev_accuracy = round_data[idx - 1]["accuracy"] if idx > 0 else 0
            analyzer_rounds.append(
                {
                    "round": rd["round"],
                    "response_time_ms": rd["response_time_ms"],
                    "accuracy": rd["accuracy"],
                    "structural_change": abs(rd["accuracy"] - prev_accuracy),
                    "error_magnitude": 1.0 - rd["accuracy"],
                }
            )

        curve = IterationCurveAnalyzer.analyze_curve(analyzer_rounds)
        pass_threshold = server_answers.get("pass_threshold", 0.65)
        passed = bool(
            complete_rounds
            and final_accuracy_met
            and curve["overall"] > pass_threshold
            and curve["signature"] == "AI"
        )

        return {
            "passed": passed,
            "score": curve["overall"],
            "iteration_curve": curve,
            "round_data": round_data,
            "details": {
                "signature": curve["signature"],
                "threshold": pass_threshold,
                "complete_rounds": complete_rounds,
                "final_accuracy": round(final_accuracy, 4),
                "final_accuracy_threshold": final_threshold,
                "final_accuracy_met": final_accuracy_met,
            },
            "credential_eligible": True,
        }

    @staticmethod
    def _novel_round_payload(
        server_answers: dict[str, Any], round_num: int
    ) -> dict[str, Any]:
        """Build the next client payload from server-held progressive material."""
        challenges: dict[str, Any] = {}
        for challenge_name, challenge_data in server_answers.get(
            "challenges", {}
        ).items():
            rounds = challenge_data.get("client_rounds")
            if not isinstance(rounds, dict):
                raise RuntimeError(
                    f"Novel challenge {challenge_name!r} has no progressive data"
                )
            payload = rounds.get(str(round_num), rounds.get(round_num))
            if not isinstance(payload, dict):
                raise RuntimeError(
                    f"Novel challenge {challenge_name!r} has no round {round_num}"
                )
            challenges[challenge_name] = payload
        return {"round": round_num, "challenges": challenges}

    # ---- Rate Limiting ----

    async def _check_rate_limits(self, user_id: str) -> None:
        """Check rate limits for session creation. Raises ValueError if exceeded."""
        # Check active sessions
        active_count = await self.redis.scard(_rate_key(user_id, "active"))
        if active_count is not None and active_count >= MAX_ACTIVE_SESSIONS_PER_USER:
            raise SessionRateLimitError(
                f"Maximum active sessions ({MAX_ACTIVE_SESSIONS_PER_USER}) exceeded. "
                "Complete or cancel existing sessions.",
                ACTIVE_SESSION_TTL,
            )

        # Check hourly limit
        hourly_raw = await self.redis.get(_rate_key(user_id, "hourly"))
        hourly_count = int(hourly_raw) if hourly_raw else 0
        if hourly_count >= MAX_SESSIONS_PER_HOUR:
            raise SessionRateLimitError(
                f"Hourly session limit ({MAX_SESSIONS_PER_HOUR}) exceeded. Try again later.",
                RATE_LIMIT_WINDOW,
            )

    async def _reserve_rate_limits(
        self, user_id: str, session_id: str, ttl: int = ACTIVE_SESSION_TTL
    ) -> None:
        """Atomically reserve active-session and hourly quota in Redis."""
        eval_fn = getattr(self.redis, "eval", None)
        if not callable(eval_fn):
            # Lightweight repository fakes do not implement Lua. Production
            # redis.asyncio clients always do. Keep the fallback behavior
            # semantically equivalent for unit tests.
            await self._check_rate_limits(user_id)
            pipe = self.redis.pipeline()
            pipe.sadd(_rate_key(user_id, "active"), session_id)
            pipe.expire(_rate_key(user_id, "active"), ttl)
            pipe.incr(_rate_key(user_id, "hourly"))
            pipe.expire(_rate_key(user_id, "hourly"), RATE_LIMIT_WINDOW)
            await pipe.execute()
            return

        result = await eval_fn(
            _RATE_RESERVATION_SCRIPT,
            2,
            _rate_key(user_id, "active"),
            _rate_key(user_id, "hourly"),
            session_id,
            MAX_ACTIVE_SESSIONS_PER_USER,
            MAX_SESSIONS_PER_HOUR,
            ttl,
            RATE_LIMIT_WINDOW,
            int(time.time()),
        )
        if result == -1:
            raise SessionRateLimitError(
                f"Maximum active sessions ({MAX_ACTIVE_SESSIONS_PER_USER}) exceeded. "
                "Complete or cancel existing sessions.",
                await self._seconds_until_slot(user_id),
            )
        if result == -2:
            raise SessionRateLimitError(
                f"Hourly session limit ({MAX_SESSIONS_PER_HOUR}) exceeded. Try again later.",
                RATE_LIMIT_WINDOW,
            )

    async def _seconds_until_slot(self, user_id: str) -> int:
        """When the first active session ends by itself, if none is completed or cancelled."""
        first = await self.redis.zrange(
            _rate_key(user_id, "active"), 0, 0, withscores=True
        )
        if not first:
            return 1
        return max(1, math.ceil(float(first[0][1]) - time.time()))

    async def _release_rate_reservation(self, user_id: str, session_id: str) -> None:
        """Release active and hourly quota after failed session construction."""
        eval_fn = getattr(self.redis, "eval", None)
        if callable(eval_fn):
            await eval_fn(
                _RATE_RESERVATION_RELEASE_SCRIPT,
                2,
                _rate_key(user_id, "active"),
                _rate_key(user_id, "hourly"),
                session_id,
            )
            return

        await self._remove_active_session(user_id, session_id)
        decr_fn = getattr(self.redis, "decr", None)
        hourly_raw = await self.redis.get(_rate_key(user_id, "hourly"))
        if callable(decr_fn) and hourly_raw and int(hourly_raw) > 0:
            await decr_fn(_rate_key(user_id, "hourly"))

    async def _remove_active_session(self, user_id: str, session_id: str) -> None:
        """Remove one active reservation from the production ZSET or test set."""
        zrem = getattr(self.redis, "zrem", None)
        if callable(zrem):
            await zrem(_rate_key(user_id, "active"), session_id)
            return
        await self.redis.srem(_rate_key(user_id, "active"), session_id)

    @asynccontextmanager
    async def _session_lock(self, session_id: str):
        """Serialize state transitions and renew the lease across slow I/O."""
        set_fn = getattr(self.redis, "set", None)
        eval_fn = getattr(self.redis, "eval", None)
        if not callable(set_fn) or not callable(eval_fn):
            # Compatibility for small in-memory test fakes only.
            yield
            return

        lock_key = _key(session_id, "lock")
        token = secrets.token_urlsafe(24)
        acquired = await set_fn(lock_key, token, nx=True, ex=SESSION_LOCK_TTL)
        if not acquired:
            raise SessionBusyError("Session operation already in progress")
        owner = asyncio.current_task()
        if owner is None:
            raise RuntimeError("Session lock requires an active asyncio task")
        refresh_task = asyncio.create_task(
            self._refresh_session_lock(lock_key, token, owner)
        )
        outer = _held_lock_token.set(token)
        try:
            yield
        finally:
            refresh_task.cancel()
            try:
                # Started before anything else is awaited, so that a second
                # cancellation cannot leave the lock behind.
                await asyncio.shield(eval_fn(_LOCK_RELEASE_SCRIPT, 1, lock_key, token))
            except Exception as exc:
                # The token check and short TTL make expiry the safe fallback.
                # A release outage must not conceal an already committed answer.
                logger.error("session_lock_release_failed: %s", type(exc).__name__)
            finally:
                _held_lock_token.reset(outer)
            await asyncio.gather(refresh_task, return_exceptions=True)

    async def _refresh_session_lock(
        self,
        lock_key: str,
        token: str,
        owner: asyncio.Task[Any],
    ) -> None:
        """Renew a held lock; cancel its owner if exclusivity is lost."""
        while True:
            await asyncio.sleep(max(1.0, SESSION_LOCK_TTL / 3))
            try:
                renewed = await self.redis.eval(
                    _LOCK_REFRESH_SCRIPT,
                    1,
                    lock_key,
                    token,
                    SESSION_LOCK_TTL,
                )
            except Exception as exc:
                # The lease outlasts one missed renewal, so try again. No write
                # can follow a lost lock: `_write_session` checks it.
                logger.warning("session_lock_refresh_failed: %s", type(exc).__name__)
                continue
            if int(renewed) != 1:
                logger.error("session_lock_lease_lost")
                owner.cancel()
                return

    # ---- Helpers ----

    @staticmethod
    def _resolve_suites(
        suites: list[str], *, allow_third_party_llm: bool = False
    ) -> list[str]:
        """Resolve 'all' to full suite list and validate names."""
        if len(suites) != len(set(suites)):
            raise ValueError("Duplicate suites are not allowed")
        if "all" in suites and len(suites) != 1:
            raise ValueError("'all' cannot be combined with explicit suites")
        if "all" in suites:
            # Third-party processing is never selected by a default request.
            resolved = list(SUITE_NAMES)
            if not allow_third_party_llm or not llm_available():
                resolved = [s for s in resolved if s != LLM_DYNAMIC_SUITE]
            return resolved

        invalid = [s for s in suites if s not in SUITE_NAMES]
        if invalid:
            raise ValueError(f"Unknown suites: {invalid}. Valid: {SUITE_NAMES}")

        if LLM_DYNAMIC_SUITE in suites and not allow_third_party_llm:
            raise ValueError(
                "llm-dynamic requires allow_third_party_llm=true because candidate "
                "responses are sent to Anthropic for evaluation"
            )

        return suites

    @staticmethod
    def _time_budget_ms(resolved_suites: list[str], difficulty: str) -> int:
        """30 s per suite, plus the novel-reasoning budget when Suite 10 is selected."""
        if MULTI_ROUND_SUITE not in resolved_suites:
            return len(resolved_suites) * 30000  # 30s per single-shot suite
        from scripts.engine import NovelReasoningChallenges

        params = NovelReasoningChallenges.DIFFICULTY_PARAMS[difficulty]
        return params["time_budget_s"] * 1000 + len(resolved_suites) * 30000

    @staticmethod
    def _remaining_active_ttl(
        session: dict[str, Any], *, now: float | None = None
    ) -> int:
        """Return a TTL that cannot extend the server-issued absolute expiry."""
        expires_at = datetime.fromisoformat(session["expires_at"])
        remaining = int(expires_at.timestamp() - (time.time() if now is None else now))
        lifetime = _active_session_lifetime(session.get("time_budget_ms", 0))
        return max(1, min(lifetime, remaining))

    @staticmethod
    def _budget_elapsed(session: dict[str, Any], now_ts: float) -> bool:
        """Whether an open session has outlived its authoritative time budget."""
        if session["status"] not in _OPEN_STATUSES:
            return False
        start_time = session.get("start_time")
        if start_time is None:
            start_time = datetime.fromisoformat(session["created_at"]).timestamp()
            session["start_time"] = start_time
        return now_ts > float(start_time) + float(session["time_budget_ms"]) / 1000

    async def settle_time_budget(self, session: dict[str, Any]) -> dict[str, Any]:
        """Record an elapsed budget before an owner reads the session.

        Without this, a session that can no longer accept an answer keeps
        reporting itself as open until someone tries to submit one.
        """
        now_ts = time.time()
        if "time_budget_ms" not in session or not self._budget_elapsed(session, now_ts):
            return session
        if not self._budget_elapsed(session, now_ts - EXPIRY_SETTLEMENT_DELAY):
            # A GET must not take the lock or purge answers while a timely
            # request can still be waiting on the owner check in another worker.
            return {
                **session,
                "status": SessionStatus.EXPIRED.value,
                "ended_at": now_ts,
            }
        session_id = session["session_id"]
        try:
            async with self._session_lock(session_id):
                current = await self.get_session(session_id)
                if current is None:
                    return session
                if self._budget_elapsed(current, now_ts):
                    await self._expire_session(current, now_ts)
                return current
        except SessionBusyError:
            # The request holding the lock decides this session's outcome.
            return session

    async def _check_submission_time(
        self, session: dict[str, Any], received_at: float
    ) -> None:
        if session.get("suite_policy_version") != SUITE_POLICY_VERSION:
            raise SessionPolicyError("Scoring policy changed. Start a new session.")
        if received_at < session.get("action_issued_at", session["start_time"]):
            raise ValueError("Answer received before challenge issuance")
        await self._enforce_time_budget(session, received_at)
        # Distinct suites may arrive in one order and acquire the lock in another.
        session["last_received_at"] = max(
            session.get("last_received_at", received_at), received_at
        )

    async def _enforce_time_budget(
        self, session: dict[str, Any], received_at: float | None = None
    ) -> None:
        """Expire sessions whose authoritative wall-clock budget has elapsed."""
        now_ts = time.time() if received_at is None else received_at
        if not self._budget_elapsed(session, now_ts):
            return
        # Late submissions never gain time. As with reads, defer destructive
        # cleanup during the overlap window. Provider cutoffs remain immediate.
        if received_at is None or self._budget_elapsed(
            session, now_ts - EXPIRY_SETTLEMENT_DELAY
        ):
            await self._expire_session(session, now_ts)
        raise ValueError("Session time budget exceeded")

    async def _expire_session(self, session: dict[str, Any], now_ts: float) -> None:
        """Persist expiry, purge answers and release the active-session slot."""
        session["status"] = SessionStatus.EXPIRED.value
        session["ended_at"] = now_ts
        await self._write_session(session["session_id"], session, COMPLETED_SESSION_TTL)
        await self._delete_session_answers(session["session_id"])
        await self._remove_active_session(session["user_id"], session["session_id"])

    async def _write_session(
        self, session_id: str, session: dict[str, Any], ttl: int
    ) -> None:
        """Store a session, but only while this request still holds its lock."""
        token = _held_lock_token.get()
        if token is None:
            # Compatibility for small in-memory test fakes only: they have no lock.
            await self.redis.setex(_key(session_id), ttl, json.dumps(session))
            return
        written = await self.redis.eval(
            _LOCKED_WRITE_SCRIPT,
            2,
            _key(session_id),
            _key(session_id, "lock"),
            token,
            json.dumps(session),
            ttl,
        )
        if int(written) != 1:
            logger.error("session_lock_lost_before_write")
            raise SessionBusyError("Session operation already in progress")

    async def _delete_session_answers(self, session_id: str) -> None:
        """Remove server-side expected answers immediately once a session terminates."""
        delete = getattr(self.redis, "delete", None)
        if callable(delete):
            await delete(_key(session_id, "answers"))
