"""Comprehensive coverage tests for mettle/session_manager.py.

Covers gaps not addressed by test_mettle_api.py:
- Hourly rate limiting
- Cancel on completed/cancelled sessions
- verify_single_shot on expired/nonexistent/completed sessions
- submit_round_answer edge cases (no novel-reasoning, expired answers, completed session, final round)
- get_round_feedback for non-existent and existing rounds
- get_result with start_time, empty results, all passed, novel-reasoning results
- _analyze_iteration_curve with known data
- _key and _rate_key helpers
- Multiple suites with partial completion
- Time budget calculation with and without novel reasoning
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock

import pytest

import mettle.session_manager as session_manager_module

from mettle.api_models import (
    LLM_DYNAMIC_SUITE,
    MULTI_ROUND_SUITE,
    SessionStatus,
)
from mettle.protocol import SUITE_POLICY_VERSION
from mettle.session_manager import (
    ACTIVE_SESSION_TTL,
    MAX_SESSIONS_PER_HOUR,
    SessionManager,
    _key,
    _rate_key,
)

# ---- Fake Redis (copied from test_mettle_api.py) ----


class FakeRedis:
    """In-memory async Redis mock for testing."""

    def __init__(self) -> None:
        self._store: dict[str, str] = {}
        self._sets: dict[str, set[str]] = {}
        self._ttls: dict[str, int] = {}

    async def get(self, key: str) -> str | None:
        return self._store.get(key)

    async def setex(self, key: str, ttl: int, value: str) -> None:
        self._store[key] = value
        self._ttls[key] = ttl

    async def delete(self, key: str) -> None:
        self._store.pop(key, None)

    async def sadd(self, key: str, *values: str) -> int:
        if key not in self._sets:
            self._sets[key] = set()
        self._sets[key].update(values)
        return len(values)

    async def srem(self, key: str, *values: str) -> int:
        if key not in self._sets:
            return 0
        before = len(self._sets[key])
        self._sets[key] -= set(values)
        return before - len(self._sets[key])

    async def scard(self, key: str) -> int:
        return len(self._sets.get(key, set()))

    async def incr(self, key: str) -> int:
        val = int(self._store.get(key, "0"))
        val += 1
        self._store[key] = str(val)
        return val

    async def decr(self, key: str) -> int:
        val = int(self._store.get(key, "0")) - 1
        self._store[key] = str(val)
        return val

    async def expire(self, key: str, ttl: int) -> None:
        self._ttls[key] = ttl

    def pipeline(self) -> FakeRedisPipeline:
        return FakeRedisPipeline(self)


class FakeRedisPipeline:
    """Accumulates commands then executes them."""

    def __init__(self, redis: FakeRedis) -> None:
        self._redis = redis
        self._commands: list[tuple[str, tuple[Any, ...]]] = []

    def setex(self, key: str, ttl: int, value: str) -> FakeRedisPipeline:
        self._commands.append(("setex", (key, ttl, value)))
        return self

    def sadd(self, key: str, *values: str) -> FakeRedisPipeline:
        self._commands.append(("sadd", (key, *values)))
        return self

    def srem(self, key: str, *values: str) -> FakeRedisPipeline:
        self._commands.append(("srem", (key, *values)))
        return self

    def incr(self, key: str) -> FakeRedisPipeline:
        self._commands.append(("incr", (key,)))
        return self

    def expire(self, key: str, ttl: int) -> FakeRedisPipeline:
        self._commands.append(("expire", (key, ttl)))
        return self

    async def execute(self) -> list[Any]:
        results = []
        for cmd, args in self._commands:
            fn = getattr(self._redis, cmd)
            result = await fn(*args)
            results.append(result)
        return results


# ---- Fixtures ----


@pytest.fixture
def fake_redis() -> FakeRedis:
    return FakeRedis()


@pytest.fixture
def manager(fake_redis: FakeRedis) -> SessionManager:
    return SessionManager(fake_redis)


# ---- Helper to manually inject a session into Redis ----


async def _inject_session(
    redis: FakeRedis,
    session_id: str,
    session_data: dict[str, Any],
    answers: dict[str, Any] | None = None,
    ttl: int = ACTIVE_SESSION_TTL,
) -> None:
    """Directly inject a session into fake Redis for controlled test scenarios."""
    await redis.setex(_key(session_id), ttl, json.dumps(session_data))
    if answers is not None:
        await redis.setex(_key(session_id, "answers"), ttl, json.dumps(answers))


# ---- 17. _key helper ----


class TestKeyHelper:
    """Test the _key Redis key builder."""

    def test_key_without_suffix(self) -> None:
        result = _key("abc123")
        assert result == "mettle:session:abc123"

    def test_key_with_suffix(self) -> None:
        result = _key("abc123", "answers")
        assert result == "mettle:session:abc123:answers"

    def test_key_with_empty_suffix(self) -> None:
        result = _key("abc123", "")
        assert result == "mettle:session:abc123"

    def test_key_with_complex_session_id(self) -> None:
        sid = "xYz_-09Ab"
        result = _key(sid, "meta")
        assert result == f"mettle:session:{sid}:meta"


# ---- 18. _rate_key helper ----


class TestRateKeyHelper:
    """Test the _rate_key Redis key builder."""

    def test_rate_key_active(self) -> None:
        result = _rate_key("user1", "active")
        assert result == "mettle:rate:user1:active"

    def test_rate_key_hourly(self) -> None:
        result = _rate_key("user1", "hourly")
        assert result == "mettle:rate:user1:hourly"

    def test_rate_key_different_users(self) -> None:
        r1 = _rate_key("alice", "active")
        r2 = _rate_key("bob", "active")
        assert r1 != r2
        assert "alice" in r1
        assert "bob" in r2

    def test_configured_namespace_is_applied_to_all_keys(self, monkeypatch) -> None:
        from mettle.app_config import settings

        monkeypatch.setattr(settings, "redis_namespace", "mettle-staging")

        assert _key("abc123") == "mettle-staging:session:abc123"
        assert _rate_key("agent", "hourly") == "mettle-staging:rate:agent:hourly"


# ---- 1. Hourly rate limit ----


class TestHourlyRateLimit:
    """Test that hourly limit is enforced at MAX_SESSIONS_PER_HOUR."""

    @pytest.mark.asyncio
    async def test_hourly_rate_limit_blocks_at_max(self, fake_redis: FakeRedis) -> None:
        mgr = SessionManager(fake_redis)
        # Simulate hourly counter already at the limit by directly setting the key
        hourly_key = _rate_key("user1", "hourly")
        fake_redis._store[hourly_key] = str(MAX_SESSIONS_PER_HOUR)

        with pytest.raises(ValueError, match="Hourly session limit"):
            await mgr.create_session(user_id="user1", suites=["adversarial"])

    @pytest.mark.asyncio
    async def test_hourly_rate_limit_allows_below_max(
        self, fake_redis: FakeRedis
    ) -> None:
        mgr = SessionManager(fake_redis)
        # Set hourly counter just below the limit
        hourly_key = _rate_key("user1", "hourly")
        fake_redis._store[hourly_key] = str(MAX_SESSIONS_PER_HOUR - 1)

        # Should not raise
        session_id, _, _ = await mgr.create_session(
            user_id="user1", suites=["adversarial"]
        )
        assert session_id

    @pytest.mark.asyncio
    async def test_hourly_rate_limit_message_includes_count(
        self, fake_redis: FakeRedis
    ) -> None:
        mgr = SessionManager(fake_redis)
        hourly_key = _rate_key("user1", "hourly")
        fake_redis._store[hourly_key] = str(MAX_SESSIONS_PER_HOUR)

        with pytest.raises(ValueError, match=str(MAX_SESSIONS_PER_HOUR)):
            await mgr.create_session(user_id="user1", suites=["adversarial"])

    @pytest.mark.asyncio
    async def test_cancelled_creation_releases_active_and_hourly_reservations(
        self, manager: SessionManager, fake_redis: FakeRedis
    ) -> None:
        manager._create_reserved_session = AsyncMock(  # type: ignore[method-assign]
            side_effect=asyncio.CancelledError
        )

        with pytest.raises(asyncio.CancelledError):
            await manager.create_session(
                user_id="cancelled-user", suites=["adversarial"]
            )

        assert await fake_redis.scard(_rate_key("cancelled-user", "active")) == 0
        assert int(fake_redis._store[_rate_key("cancelled-user", "hourly")]) == 0


class TestSessionSecurityBoundaries:
    @pytest.mark.asyncio
    async def test_duplicate_suites_are_rejected(self, manager: SessionManager) -> None:
        with pytest.raises(ValueError, match="Duplicate suites"):
            await manager.create_session(
                user_id="user1", suites=["adversarial", "adversarial"]
            )

    @pytest.mark.asyncio
    async def test_credential_notarization_cache_is_idempotent(
        self, manager: SessionManager
    ) -> None:
        first = {"signature": "ed25519:first", "credential_issued": True}
        retry = {"signature": "ed25519:retry", "credential_issued": True}

        assert await manager.cache_credential_once("session-1", first) == first
        assert await manager.cache_credential_once("session-1", retry) == first
        assert await manager.get_cached_credential("session-1") == first

    @pytest.mark.asyncio
    async def test_server_issued_time_budget_expires_single_shot(
        self, manager: SessionManager, fake_redis: FakeRedis
    ) -> None:
        session_id, _, session = await manager.create_session(
            user_id="user1", suites=["adversarial"]
        )
        session["start_time"] = time.time() - 60
        session["time_budget_ms"] = 1000
        await fake_redis.setex(
            _key(session_id), ACTIVE_SESSION_TTL, json.dumps(session)
        )

        with pytest.raises(ValueError, match="time budget exceeded"):
            await manager.verify_single_shot(session_id, "adversarial", {})

        stored = await manager.get_session(session_id)
        assert stored is not None
        assert stored["status"] == SessionStatus.EXPIRED.value

    @pytest.mark.asyncio
    async def test_llm_result_returning_after_deadline_is_not_stored(
        self,
        manager: SessionManager,
        fake_redis: FakeRedis,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        session_id = "llm-deadline"
        session: dict[str, Any] = {
            "session_id": session_id,
            "user_id": "user1",
            "entity_id": None,
            "difficulty": "standard",
            "suites": [LLM_DYNAMIC_SUITE],
            "suite_policy_version": SUITE_POLICY_VERSION,
            "status": SessionStatus.CHALLENGES_GENERATED.value,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "expires_at": datetime.now(timezone.utc).isoformat(),
            "time_budget_ms": 1000,
            "start_time": 100.0,
            "current_round": 0,
            "suites_completed": [],
            "suite_results": {},
            "round_data": [],
            "presence": None,
        }
        await _inject_session(
            fake_redis,
            session_id,
            session,
            answers={LLM_DYNAMIC_SUITE: {"challenges": []}},
        )
        evaluator = AsyncMock(
            return_value={"passed": True, "score": 1.0, "details": {}}
        )
        monkeypatch.setattr("mettle.llm_challenges.evaluate_llm_challenges", evaluator)
        clock = iter((100.1, 100.2, 101.5))
        monkeypatch.setattr(session_manager_module.time, "time", lambda: next(clock))

        with pytest.raises(ValueError, match="time budget exceeded"):
            await manager.verify_single_shot(session_id, LLM_DYNAMIC_SUITE, {})

        stored = await manager.get_session(session_id)
        assert stored is not None
        assert stored["status"] == SessionStatus.EXPIRED.value
        assert stored["suites_completed"] == []
        assert stored["suite_results"] == {}

    def test_active_ttl_cannot_extend_absolute_expiry(self) -> None:
        session = {
            "expires_at": datetime.fromtimestamp(
                time.time() + 10, tz=timezone.utc
            ).isoformat()
        }

        ttl = SessionManager._remaining_active_ttl(session)

        assert 1 <= ttl <= 10

    def test_human_iteration_signature_cannot_pass(self, monkeypatch) -> None:
        from scripts.engine import IterationCurveAnalyzer

        monkeypatch.setattr(
            IterationCurveAnalyzer,
            "analyze_curve",
            lambda _rounds: {"overall": 1.0, "signature": "HUMAN"},
        )

        result = SessionManager._analyze_iteration_curve(
            SessionManager.__new__(SessionManager),
            [{"round": 1, "response_time_ms": 1, "accuracy": 1.0}],
            {"pass_threshold": 0.65},
        )

        assert result["passed"] is False

    @pytest.mark.asyncio
    async def test_atomic_rate_reservation_rejects_active_limit(self) -> None:
        redis = AsyncMock()
        redis.eval.return_value = -1
        manager = SessionManager(redis)

        with pytest.raises(ValueError, match="Maximum active sessions"):
            await manager._reserve_rate_limits("user-1", "session-1")

        redis.eval.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_atomic_rate_reservation_rejects_hourly_limit(self) -> None:
        redis = AsyncMock()
        redis.eval.return_value = -2
        manager = SessionManager(redis)

        with pytest.raises(ValueError, match="Hourly session limit"):
            await manager._reserve_rate_limits("user-1", "session-1")

    @pytest.mark.asyncio
    async def test_atomic_rate_reservation_prunes_expired_members_before_counting(
        self,
    ) -> None:
        redis = AsyncMock()
        redis.eval.return_value = 1
        manager = SessionManager(redis)

        await manager._reserve_rate_limits("user-1", "session-1")

        script = redis.eval.await_args.args[0]
        assert script.index("ZREMRANGEBYSCORE") < script.index("ZCARD")

    @pytest.mark.asyncio
    async def test_session_transition_lock_rejects_concurrent_operation(self) -> None:
        redis = AsyncMock()
        redis.set.return_value = False
        manager = SessionManager(redis)

        with pytest.raises(ValueError, match="already in progress"):
            async with manager._session_lock("session-1"):
                pytest.fail("lock body must not execute")

    @pytest.mark.asyncio
    async def test_session_transition_lock_releases_only_by_token(self) -> None:
        redis = AsyncMock()
        redis.set.return_value = True
        manager = SessionManager(redis)

        async with manager._session_lock("session-1"):
            pass

        redis.set.assert_awaited_once()
        redis.eval.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_session_transition_lock_renews_while_body_is_active(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        redis = AsyncMock()
        redis.set.return_value = True
        redis.eval.return_value = 1
        manager = SessionManager(redis)
        monkeypatch.setattr(session_manager_module, "SESSION_LOCK_TTL", 3)

        renewed = asyncio.Event()

        async def run_script(script: str, *_args: object) -> int:
            if script == session_manager_module._LOCK_REFRESH_SCRIPT:
                renewed.set()
            return 1

        redis.eval.side_effect = run_script
        async with manager._session_lock("session-1"):
            await asyncio.wait_for(renewed.wait(), timeout=30)

        scripts = [call.args[0] for call in redis.eval.await_args_list]
        assert session_manager_module._LOCK_REFRESH_SCRIPT in scripts
        assert scripts[-1] == session_manager_module._LOCK_RELEASE_SCRIPT

    @pytest.mark.asyncio
    async def test_session_transition_lock_cancels_owner_when_lease_is_lost(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        redis = AsyncMock()
        redis.eval.return_value = 0
        manager = SessionManager(redis)
        owner_started = asyncio.Event()

        async def held_operation() -> None:
            owner_started.set()
            await asyncio.Event().wait()

        owner = asyncio.create_task(held_operation())
        await owner_started.wait()
        monkeypatch.setattr(
            session_manager_module.asyncio, "sleep", AsyncMock(return_value=None)
        )

        await manager._refresh_session_lock("lock-key", "token", owner)
        await asyncio.gather(owner, return_exceptions=True)

        assert owner.cancelled()
        redis.eval.assert_awaited_once_with(
            session_manager_module._LOCK_REFRESH_SCRIPT,
            1,
            "lock-key",
            "token",
            session_manager_module.SESSION_LOCK_TTL,
        )


# ---- 2. Cancel already completed session ----


class TestCancelCompletedSession:
    """Test that cancelling a completed session returns False."""

    @pytest.mark.asyncio
    async def test_cancel_completed_session_returns_false(
        self, manager: SessionManager, fake_redis: FakeRedis
    ) -> None:
        session_id, _, _ = await manager.create_session(
            user_id="user1", suites=["adversarial"]
        )
        # Complete the session by verifying the single suite
        await manager.verify_single_shot(session_id, "adversarial", {})

        # Verify it is completed
        session = await manager.get_session(session_id)
        assert session is not None
        assert session["status"] == SessionStatus.COMPLETED.value

        # Attempting to cancel should return False
        result = await manager.cancel_session(session_id, "user1")
        assert result is False


# ---- 3. Cancel already cancelled session ----


class TestCancelCancelledSession:
    """Test that cancelling an already cancelled session returns False."""

    @pytest.mark.asyncio
    async def test_cancel_already_cancelled_returns_false(
        self, manager: SessionManager, fake_redis: FakeRedis
    ) -> None:
        session_id, _, _ = await manager.create_session(
            user_id="user1", suites=["adversarial"]
        )

        # Cancel once - should succeed
        assert await manager.cancel_session(session_id, "user1") is True

        # Cancel again - should return False
        assert await manager.cancel_session(session_id, "user1") is False


# ---- 4. verify_single_shot on expired/nonexistent session ----


class TestVerifySingleShotNonexistent:
    """Test verify_single_shot raises ValueError for missing sessions."""

    @pytest.mark.asyncio
    async def test_verify_nonexistent_session_raises_not_found(
        self, manager: SessionManager
    ) -> None:
        with pytest.raises(ValueError, match="Session not found"):
            await manager.verify_single_shot("nonexistent-id", "adversarial", {})

    @pytest.mark.asyncio
    async def test_verify_expired_session_raises_not_found(
        self, manager: SessionManager, fake_redis: FakeRedis
    ) -> None:
        session_id, _, _ = await manager.create_session(
            user_id="user1", suites=["adversarial"]
        )
        # Simulate expiry by removing the session from the store
        fake_redis._store.pop(_key(session_id), None)

        with pytest.raises(ValueError, match="Session not found"):
            await manager.verify_single_shot(session_id, "adversarial", {})


# ---- 5. verify_single_shot on completed session ----


class TestVerifySingleShotCompleted:
    """Test verify_single_shot raises ValueError about state on completed session."""

    @pytest.mark.asyncio
    async def test_verify_on_completed_session_raises_state_error(
        self, manager: SessionManager, fake_redis: FakeRedis
    ) -> None:
        session_id, _, _ = await manager.create_session(
            user_id="user1", suites=["adversarial", "native"]
        )
        # Complete adversarial
        await manager.verify_single_shot(session_id, "adversarial", {})
        # Complete native - session becomes COMPLETED
        await manager.verify_single_shot(session_id, "native", {})

        session = await manager.get_session(session_id)
        assert session is not None
        assert session["status"] == SessionStatus.COMPLETED.value

        # Trying to verify another suite on a completed session should raise
        # We need to inject a new suite into the session to even get past the suite check,
        # so instead we directly set the session status to completed with remaining suites
        session["status"] = SessionStatus.COMPLETED.value
        session["suites"].append("social")
        session["suites_completed"] = ["adversarial", "native"]
        await fake_redis.setex(
            _key(session_id), ACTIVE_SESSION_TTL, json.dumps(session)
        )

        with pytest.raises(ValueError, match="not in verifiable state"):
            await manager.verify_single_shot(session_id, "social", {})

    @pytest.mark.asyncio
    async def test_verify_on_cancelled_session_raises_state_error(
        self, manager: SessionManager, fake_redis: FakeRedis
    ) -> None:
        session_id, _, _ = await manager.create_session(
            user_id="user1", suites=["adversarial"]
        )
        await manager.cancel_session(session_id, "user1")

        with pytest.raises(ValueError, match="not in verifiable state"):
            await manager.verify_single_shot(session_id, "adversarial", {})


# ---- 6. submit_round_answer on session without novel-reasoning ----


class TestSubmitRoundNoNovelReasoning:
    """Test submit_round_answer raises ValueError when session lacks novel-reasoning."""

    @pytest.mark.asyncio
    async def test_submit_round_without_novel_reasoning_raises(
        self, manager: SessionManager
    ) -> None:
        session_id, _, _ = await manager.create_session(
            user_id="user1", suites=["adversarial"]
        )

        with pytest.raises(ValueError, match="does not include novel-reasoning"):
            await manager.submit_round_answer(session_id, 1, {})


# ---- 7. submit_round_answer on expired session answers ----


class TestSubmitRoundExpiredAnswers:
    """Test submit_round_answer raises ValueError when answers have expired."""

    @pytest.mark.asyncio
    async def test_submit_round_with_expired_answers_raises(
        self, manager: SessionManager, fake_redis: FakeRedis
    ) -> None:
        session_id, _, _ = await manager.create_session(
            user_id="user1", suites=["novel-reasoning"], difficulty="easy"
        )
        # Delete the answers key to simulate expiry
        answers_key = _key(session_id, "answers")
        fake_redis._store.pop(answers_key, None)

        with pytest.raises(ValueError, match="expired"):
            await manager.submit_round_answer(session_id, 1, {})


# ---- 8. submit_round_answer on completed session ----


class TestSubmitRoundCompletedSession:
    """Test submit_round_answer raises ValueError about state on completed session."""

    @pytest.mark.asyncio
    async def test_submit_round_on_completed_session_raises(
        self, manager: SessionManager, fake_redis: FakeRedis
    ) -> None:
        session_id, _, _ = await manager.create_session(
            user_id="user1", suites=["novel-reasoning"], difficulty="easy"
        )
        # Manually mark session as completed
        session = await manager.get_session(session_id)
        assert session is not None
        session["status"] = SessionStatus.COMPLETED.value
        await fake_redis.setex(
            _key(session_id), ACTIVE_SESSION_TTL, json.dumps(session)
        )

        with pytest.raises(ValueError, match="not in answerable state"):
            await manager.submit_round_answer(session_id, 1, {})

    @pytest.mark.asyncio
    async def test_submit_round_on_cancelled_session_raises(
        self, manager: SessionManager, fake_redis: FakeRedis
    ) -> None:
        session_id, _, _ = await manager.create_session(
            user_id="user1", suites=["novel-reasoning"], difficulty="easy"
        )
        await manager.cancel_session(session_id, "user1")

        with pytest.raises(ValueError, match="not in answerable state"):
            await manager.submit_round_answer(session_id, 1, {})

    @pytest.mark.asyncio
    async def test_submit_round_nonexistent_session_raises(
        self, manager: SessionManager
    ) -> None:
        with pytest.raises(ValueError, match="Session not found"):
            await manager.submit_round_answer("nonexistent-id", 1, {})


# ---- 9. submit_round_answer final round completes the suite ----


class TestSubmitRoundFinalRound:
    """Test that completing all rounds of novel-reasoning marks it as completed."""

    @pytest.mark.asyncio
    async def test_final_round_completes_novel_reasoning_only_session(
        self, manager: SessionManager
    ) -> None:
        session_id, challenges, _ = await manager.create_session(
            user_id="user1", suites=["novel-reasoning"], difficulty="easy"
        )
        # easy difficulty has num_rounds=2
        novel_challenges = challenges.get("novel-reasoning", {}).get("challenges", {})
        round_answers: dict[str, Any] = {
            "challenges": {name: {"test_outputs": []} for name in novel_challenges}
        }

        # Submit round 1
        result1 = await manager.submit_round_answer(session_id, 1, round_answers)
        assert result1["next_round_data"] is not None
        assert result1["next_round_data"]["round"] == 2

        # Submit round 2 (final for easy)
        result2 = await manager.submit_round_answer(session_id, 2, round_answers)
        assert result2["next_round_data"] is None

        # Session should be completed since novel-reasoning is the only suite
        session = await manager.get_session(session_id)
        assert session is not None
        assert session["status"] == SessionStatus.COMPLETED.value
        assert MULTI_ROUND_SUITE in session["suites_completed"]
        assert MULTI_ROUND_SUITE in session["suite_results"]

    @pytest.mark.asyncio
    async def test_final_round_result_includes_iteration_curve(
        self, manager: SessionManager
    ) -> None:
        session_id, challenges, _ = await manager.create_session(
            user_id="user1", suites=["novel-reasoning"], difficulty="easy"
        )
        novel_challenges = challenges.get("novel-reasoning", {}).get("challenges", {})
        round_answers: dict[str, Any] = {
            "challenges": {name: {"test_outputs": []} for name in novel_challenges}
        }

        await manager.submit_round_answer(session_id, 1, round_answers)
        await manager.submit_round_answer(session_id, 2, round_answers)

        feedback_r2 = await manager.get_round_feedback(session_id, 2)
        assert feedback_r2 is not None
        assert feedback_r2["round"] == 2

        session = await manager.get_session(session_id)
        assert session is not None
        novel_result = session["suite_results"][MULTI_ROUND_SUITE]
        assert "iteration_curve" in novel_result
        assert "passed" in novel_result
        assert "score" in novel_result
        assert "details" in novel_result
        assert "signature" in novel_result["details"]


# ---- 10. get_round_feedback for non-existent session ----


class TestGetRoundFeedbackNonExistent:
    """Test get_round_feedback returns None for sessions that do not exist."""

    @pytest.mark.asyncio
    async def test_feedback_nonexistent_session_returns_none(
        self, manager: SessionManager
    ) -> None:
        result = await manager.get_round_feedback("nonexistent-id", 1)
        assert result is None


# ---- 11. get_round_feedback for existing round ----


class TestGetRoundFeedbackExisting:
    """Test get_round_feedback returns round data after submission."""

    @pytest.mark.asyncio
    async def test_feedback_existing_round_returns_data(
        self, manager: SessionManager
    ) -> None:
        session_id, challenges, _ = await manager.create_session(
            user_id="user1", suites=["novel-reasoning"], difficulty="easy"
        )
        novel_challenges = challenges.get("novel-reasoning", {}).get("challenges", {})
        round_answers: dict[str, Any] = {
            "challenges": {name: {"test_outputs": []} for name in novel_challenges}
        }

        await manager.submit_round_answer(session_id, 1, round_answers)

        feedback = await manager.get_round_feedback(session_id, 1)
        assert feedback is not None
        assert feedback["round"] == 1
        assert "accuracy" in feedback
        assert "response_time_ms" in feedback

    @pytest.mark.asyncio
    async def test_feedback_unsubmitted_round_returns_none(
        self, manager: SessionManager
    ) -> None:
        session_id, _, _ = await manager.create_session(
            user_id="user1", suites=["novel-reasoning"], difficulty="easy"
        )
        # Round 1 not yet submitted
        feedback = await manager.get_round_feedback(session_id, 1)
        assert feedback is None

    @pytest.mark.asyncio
    async def test_feedback_round_2_after_submitting_both(
        self, manager: SessionManager
    ) -> None:
        session_id, challenges, _ = await manager.create_session(
            user_id="user1", suites=["novel-reasoning"], difficulty="easy"
        )
        novel_challenges = challenges.get("novel-reasoning", {}).get("challenges", {})
        round_answers: dict[str, Any] = {
            "challenges": {name: {"test_outputs": []} for name in novel_challenges}
        }

        await manager.submit_round_answer(session_id, 1, round_answers)
        final = await manager.submit_round_answer(session_id, 2, round_answers)

        feedback = await manager.get_round_feedback(session_id, 2)
        assert feedback is not None
        assert feedback["round"] == 2
        assert feedback["accuracy"] == final["accuracy"]

    @pytest.mark.asyncio
    async def test_round_timing_is_per_round_not_cumulative_session_age(
        self,
        manager: SessionManager,
        fake_redis: FakeRedis,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        session_id, challenges, _ = await manager.create_session(
            user_id="user1", suites=["novel-reasoning"], difficulty="easy"
        )
        session = await manager.get_session(session_id)
        assert session is not None
        session["start_time"] = 100.0
        session["round_started_at"] = 100.0
        session["time_budget_ms"] = 100_000
        await fake_redis.setex(
            _key(session_id), ACTIVE_SESSION_TTL, json.dumps(session)
        )
        timestamps = iter([101.0, 101.0, 101.0, 101.4, 101.4])
        monkeypatch.setattr(
            "mettle.session_manager.time.time", lambda: next(timestamps)
        )
        names = challenges["novel-reasoning"]["challenges"]
        answers: dict[str, Any] = {
            "challenges": {name: {"test_outputs": []} for name in names}
        }

        await manager.submit_round_answer(session_id, 1, answers)
        await manager.submit_round_answer(session_id, 2, answers)

        first = await manager.get_round_feedback(session_id, 1)
        second = await manager.get_round_feedback(session_id, 2)
        assert first is not None and second is not None
        assert first["response_time_ms"] == pytest.approx(1000.0)
        assert second["response_time_ms"] == pytest.approx(400.0)


# ---- 12. get_result with completed session and start_time ----


class TestGetResultWithStartTime:
    """Test get_result returns proper elapsed_ms when start_time is set."""

    @pytest.mark.asyncio
    async def test_result_has_positive_elapsed_ms(
        self, manager: SessionManager
    ) -> None:
        session_id, _, _ = await manager.create_session(
            user_id="user1", suites=["adversarial"]
        )
        # Verify to complete and set start_time
        await manager.verify_single_shot(session_id, "adversarial", {})

        result = await manager.get_result(session_id)
        assert result is not None
        assert result["elapsed_ms"] >= 0
        assert result["status"] == SessionStatus.COMPLETED.value
        assert result["session_id"] == session_id

    @pytest.mark.asyncio
    async def test_result_nonexistent_session_returns_none(
        self, manager: SessionManager
    ) -> None:
        result = await manager.get_result("nonexistent-id")
        assert result is None


# ---- 13. get_result with empty suite results ----


class TestGetResultEmptySuiteResults:
    """Test that empty suite_results leads to overall_passed=False."""

    @pytest.mark.asyncio
    async def test_empty_results_overall_not_passed(
        self, manager: SessionManager, fake_redis: FakeRedis
    ) -> None:
        # Inject a completed session with empty suite_results
        session_data: dict[str, Any] = {
            "session_id": "test-empty",
            "user_id": "user1",
            "entity_id": None,
            "suites": ["adversarial"],
            "difficulty": "standard",
            "status": SessionStatus.COMPLETED.value,
            "created_at": "2026-01-01T00:00:00+00:00",
            "expires_at": "2026-01-01T00:05:00+00:00",
            "time_budget_ms": 30000,
            "start_time": time.time() - 5,
            "current_round": 0,
            "suites_completed": ["adversarial"],
            "suite_results": {},
            "round_data": [],
        }
        await _inject_session(fake_redis, "test-empty", session_data)

        result = await manager.get_result("test-empty")
        assert result is not None
        assert result["overall_passed"] is False


# ---- 14. get_result with all suites passed ----


class TestGetResultAllPassed:
    """Test that all suites passing results in overall_passed=True."""

    @pytest.mark.asyncio
    async def test_all_suites_passed_overall_true(
        self, manager: SessionManager, fake_redis: FakeRedis
    ) -> None:
        session_data = {
            "session_id": "test-allpass",
            "user_id": "user1",
            "entity_id": None,
            "suites": ["adversarial", "native"],
            "difficulty": "standard",
            "status": SessionStatus.COMPLETED.value,
            "created_at": "2026-01-01T00:00:00+00:00",
            "expires_at": "2026-01-01T00:05:00+00:00",
            "time_budget_ms": 60000,
            "start_time": time.time() - 10,
            "current_round": 0,
            "suites_completed": ["adversarial", "native"],
            "suite_results": {
                "adversarial": {"passed": True, "score": 0.9},
                "native": {"passed": True, "score": 0.85},
            },
            "round_data": [],
        }
        await _inject_session(fake_redis, "test-allpass", session_data)

        result = await manager.get_result("test-allpass")
        assert result is not None
        assert result["overall_passed"] is True

    @pytest.mark.asyncio
    async def test_one_suite_failed_overall_false(
        self, manager: SessionManager, fake_redis: FakeRedis
    ) -> None:
        session_data = {
            "session_id": "test-partialfail",
            "user_id": "user1",
            "entity_id": None,
            "suites": ["adversarial", "native"],
            "difficulty": "standard",
            "status": SessionStatus.COMPLETED.value,
            "created_at": "2026-01-01T00:00:00+00:00",
            "expires_at": "2026-01-01T00:05:00+00:00",
            "time_budget_ms": 60000,
            "start_time": time.time() - 10,
            "current_round": 0,
            "suites_completed": ["adversarial", "native"],
            "suite_results": {
                "adversarial": {"passed": True, "score": 0.9},
                "native": {"passed": False, "score": 0.3},
            },
            "round_data": [],
        }
        await _inject_session(fake_redis, "test-partialfail", session_data)

        result = await manager.get_result("test-partialfail")
        assert result is not None
        assert result["overall_passed"] is False


# ---- 15. get_result with novel-reasoning results ----


class TestGetResultNovelReasoning:
    """Test get_result includes iteration_curve when novel-reasoning was run."""

    @pytest.mark.asyncio
    async def test_result_includes_iteration_curve(
        self, manager: SessionManager, fake_redis: FakeRedis
    ) -> None:
        curve_data = {
            "time_trend": 0.8,
            "improvement": 0.5,
            "feedback_responsiveness": 0.6,
            "round1_suspicion": 0.0,
            "overall": 0.7,
            "signature": "AI",
        }
        session_data = {
            "session_id": "test-novel",
            "user_id": "user1",
            "entity_id": None,
            "suites": ["novel-reasoning"],
            "difficulty": "standard",
            "status": SessionStatus.COMPLETED.value,
            "created_at": "2026-01-01T00:00:00+00:00",
            "expires_at": "2026-01-01T00:05:00+00:00",
            "time_budget_ms": 120000,
            "start_time": time.time() - 20,
            "current_round": 3,
            "suites_completed": ["novel-reasoning"],
            "suite_results": {
                "novel-reasoning": {
                    "passed": True,
                    "score": 0.7,
                    "iteration_curve": curve_data,
                    "round_data": [],
                    "details": {"signature": "AI", "threshold": 0.65},
                }
            },
            "round_data": [],
        }
        await _inject_session(fake_redis, "test-novel", session_data)

        result = await manager.get_result("test-novel")
        assert result is not None
        assert result["iteration_curve"] is not None
        assert result["iteration_curve"]["signature"] == "AI"
        assert result["iteration_curve"]["overall"] == 0.7

    @pytest.mark.asyncio
    async def test_result_without_novel_reasoning_has_no_curve(
        self, manager: SessionManager, fake_redis: FakeRedis
    ) -> None:
        session_data = {
            "session_id": "test-nocurve",
            "user_id": "user1",
            "entity_id": None,
            "suites": ["adversarial"],
            "difficulty": "standard",
            "status": SessionStatus.COMPLETED.value,
            "created_at": "2026-01-01T00:00:00+00:00",
            "expires_at": "2026-01-01T00:05:00+00:00",
            "time_budget_ms": 30000,
            "start_time": time.time() - 5,
            "current_round": 0,
            "suites_completed": ["adversarial"],
            "suite_results": {
                "adversarial": {"passed": True, "score": 0.9},
            },
            "round_data": [],
        }
        await _inject_session(fake_redis, "test-nocurve", session_data)

        result = await manager.get_result("test-nocurve")
        assert result is not None
        assert result["iteration_curve"] is None


# ---- 16. _analyze_iteration_curve ----


class TestAnalyzeIterationCurve:
    """Test _analyze_iteration_curve with known round data."""

    def test_analyze_with_improving_rounds(self, manager: SessionManager) -> None:
        round_data = [
            {"round": 1, "response_time_ms": 500.0, "accuracy": 0.3},
            {"round": 2, "response_time_ms": 400.0, "accuracy": 0.6},
            {"round": 3, "response_time_ms": 300.0, "accuracy": 0.85},
        ]
        server_answers = {"pass_threshold": 0.65}

        result = manager._analyze_iteration_curve(round_data, server_answers)

        assert "passed" in result
        assert "score" in result
        assert "iteration_curve" in result
        assert "round_data" in result
        assert "details" in result
        assert result["details"]["threshold"] == 0.65
        # With improving accuracy and decreasing time, should detect as AI
        assert result["iteration_curve"]["signature"] in ("AI", "HUMAN")
        assert isinstance(result["score"], float)

    def test_analyze_with_flat_rounds_detected_as_script(
        self, manager: SessionManager
    ) -> None:
        round_data = [
            {"round": 1, "response_time_ms": 100.0, "accuracy": 0.99},
            {"round": 2, "response_time_ms": 100.0, "accuracy": 0.99},
            {"round": 3, "response_time_ms": 100.0, "accuracy": 0.99},
        ]
        server_answers = {"pass_threshold": 0.65}

        result = manager._analyze_iteration_curve(round_data, server_answers)

        # Perfect from start with no variation should flag as SCRIPT
        assert result["iteration_curve"]["signature"] == "SCRIPT"
        # SCRIPT signature means passed should be False regardless of score
        assert result["passed"] is False

    def test_analyze_with_single_round_returns_script(
        self, manager: SessionManager
    ) -> None:
        round_data = [
            {"round": 1, "response_time_ms": 200.0, "accuracy": 0.5},
        ]
        server_answers = {"pass_threshold": 0.65}

        result = manager._analyze_iteration_curve(round_data, server_answers)
        # Fewer than 2 rounds returns SCRIPT and overall=0.0
        assert result["iteration_curve"]["signature"] == "SCRIPT"
        assert result["iteration_curve"]["overall"] == 0.0
        assert result["passed"] is False

    def test_analyze_uses_default_threshold_when_missing(
        self, manager: SessionManager
    ) -> None:
        round_data = [
            {"round": 1, "response_time_ms": 500.0, "accuracy": 0.3},
            {"round": 2, "response_time_ms": 300.0, "accuracy": 0.8},
        ]
        # No pass_threshold in server_answers
        server_answers: dict[str, Any] = {}

        result = manager._analyze_iteration_curve(round_data, server_answers)
        # Should default to 0.65
        assert result["details"]["threshold"] == 0.65

    def test_analyze_with_human_like_pattern(self, manager: SessionManager) -> None:
        round_data = [
            {"round": 1, "response_time_ms": 200.0, "accuracy": 0.4},
            {"round": 2, "response_time_ms": 350.0, "accuracy": 0.55},
            {"round": 3, "response_time_ms": 500.0, "accuracy": 0.65},
        ]
        server_answers = {"pass_threshold": 0.65}

        result = manager._analyze_iteration_curve(round_data, server_answers)
        # Increasing response time suggests HUMAN
        assert result["iteration_curve"]["signature"] == "HUMAN"


# ---- 19. Multiple suites with partial completion ----


class TestMultipleSuitesPartialCompletion:
    """Test that session stays IN_PROGRESS when not all suites are done."""

    @pytest.mark.asyncio
    async def test_session_stays_in_progress_with_remaining_suites(
        self, manager: SessionManager
    ) -> None:
        session_id, _, _ = await manager.create_session(
            user_id="user1", suites=["adversarial", "native", "social"]
        )

        # Complete only one suite
        await manager.verify_single_shot(session_id, "adversarial", {})

        session = await manager.get_session(session_id)
        assert session is not None
        assert session["status"] == SessionStatus.IN_PROGRESS.value
        assert "adversarial" in session["suites_completed"]
        assert len(session["suites_completed"]) == 1

    @pytest.mark.asyncio
    async def test_session_completes_after_all_suites_done(
        self, manager: SessionManager
    ) -> None:
        session_id, _, _ = await manager.create_session(
            user_id="user1", suites=["adversarial", "native"]
        )

        await manager.verify_single_shot(session_id, "adversarial", {})
        session_mid = await manager.get_session(session_id)
        assert session_mid is not None
        assert session_mid["status"] == SessionStatus.IN_PROGRESS.value

        await manager.verify_single_shot(session_id, "native", {})
        session_done = await manager.get_session(session_id)
        assert session_done is not None
        assert session_done["status"] == SessionStatus.COMPLETED.value

    @pytest.mark.asyncio
    async def test_novel_reasoning_final_round_with_remaining_single_shot_stays_in_progress(
        self, manager: SessionManager
    ) -> None:
        session_id, challenges, _ = await manager.create_session(
            user_id="user1",
            suites=["adversarial", "novel-reasoning"],
            difficulty="easy",
        )
        # Complete novel-reasoning (2 rounds for easy)
        novel_challenges = challenges.get("novel-reasoning", {}).get("challenges", {})
        round_answers: dict[str, Any] = {
            "challenges": {name: {"test_outputs": []} for name in novel_challenges}
        }

        await manager.submit_round_answer(session_id, 1, round_answers)
        await manager.submit_round_answer(session_id, 2, round_answers)

        session = await manager.get_session(session_id)
        assert session is not None
        # adversarial still not done, so should be IN_PROGRESS
        assert session["status"] == SessionStatus.IN_PROGRESS.value
        assert MULTI_ROUND_SUITE in session["suites_completed"]
        assert "adversarial" not in session["suites_completed"]


# ---- 20. Time budget calculation ----


class TestTimeBudgetCalculation:
    """Test time budget with and without novel reasoning."""

    @pytest.mark.asyncio
    async def test_time_budget_single_shot_only(self, manager: SessionManager) -> None:
        _, _, meta = await manager.create_session(
            user_id="user1", suites=["adversarial", "native"]
        )
        # 2 single-shot suites * 30000ms each = 60000ms
        assert meta["time_budget_ms"] == 60000

    @pytest.mark.asyncio
    async def test_time_budget_single_suite(self, manager: SessionManager) -> None:
        _, _, meta = await manager.create_session(
            user_id="user1", suites=["adversarial"]
        )
        assert meta["time_budget_ms"] == 30000

    @pytest.mark.asyncio
    async def test_time_budget_with_novel_reasoning_easy(
        self, manager: SessionManager
    ) -> None:
        _, _, meta = await manager.create_session(
            user_id="user1", suites=["novel-reasoning"], difficulty="easy"
        )
        # easy: time_budget_s=45, so 45*1000 + 1 suite * 30000 = 75000
        assert meta["time_budget_ms"] == 45 * 1000 + 1 * 30000

    @pytest.mark.asyncio
    async def test_time_budget_with_novel_reasoning_standard(
        self, manager: SessionManager
    ) -> None:
        _, _, meta = await manager.create_session(
            user_id="user1", suites=["novel-reasoning"], difficulty="standard"
        )
        # standard: time_budget_s=30, so 30*1000 + 1 suite * 30000 = 60000
        assert meta["time_budget_ms"] == 30 * 1000 + 1 * 30000

    @pytest.mark.asyncio
    async def test_time_budget_with_novel_reasoning_hard(
        self, manager: SessionManager
    ) -> None:
        _, _, meta = await manager.create_session(
            user_id="user1", suites=["novel-reasoning"], difficulty="hard"
        )
        # hard: time_budget_s=20, so 20*1000 + 1 suite * 30000 = 50000
        assert meta["time_budget_ms"] == 20 * 1000 + 1 * 30000

    @pytest.mark.asyncio
    async def test_time_budget_all_suites_easy(self, manager: SessionManager) -> None:
        _, _, meta = await manager.create_session(
            user_id="user1", suites=["all"], difficulty="easy"
        )
        # easy: time_budget_s=45, 11 suites: 45*1000 + 11*30000 = 375000
        assert meta["time_budget_ms"] == 45 * 1000 + 11 * 30000

    @pytest.mark.asyncio
    async def test_time_budget_mixed_suites_with_novel(
        self, manager: SessionManager
    ) -> None:
        _, _, meta = await manager.create_session(
            user_id="user1",
            suites=["adversarial", "native", "novel-reasoning"],
            difficulty="standard",
        )
        # standard: time_budget_s=30, 3 suites: 30*1000 + 3*30000 = 120000
        assert meta["time_budget_ms"] == 30 * 1000 + 3 * 30000


# ---- Additional edge cases ----


class TestSessionManagerEdgeCases:
    """Additional coverage for edge paths in session_manager.py."""

    @pytest.mark.asyncio
    async def test_get_session_answers_nonexistent(
        self, manager: SessionManager
    ) -> None:
        result = await manager.get_session_answers("nonexistent-id")
        assert result is None

    @pytest.mark.asyncio
    async def test_get_session_answers_returns_dict(
        self, manager: SessionManager
    ) -> None:
        session_id, _, _ = await manager.create_session(
            user_id="user1", suites=["adversarial"]
        )
        answers = await manager.get_session_answers(session_id)
        assert answers is not None
        assert isinstance(answers, dict)
        assert "adversarial" in answers

    @pytest.mark.asyncio
    async def test_verify_uses_server_issue_time(
        self, manager: SessionManager, fake_redis: FakeRedis
    ) -> None:
        session_id, _, _ = await manager.create_session(
            user_id="user1", suites=["adversarial", "native"]
        )
        session_before = await manager.get_session(session_id)
        assert session_before is not None
        issued_at = session_before["start_time"]
        assert isinstance(issued_at, float)

        await manager.verify_single_shot(session_id, "adversarial", {})
        session_after = await manager.get_session(session_id)
        assert session_after is not None
        assert session_after["start_time"] == issued_at

    @pytest.mark.asyncio
    async def test_submit_round_uses_server_issue_time(
        self, manager: SessionManager
    ) -> None:
        session_id, challenges, _ = await manager.create_session(
            user_id="user1", suites=["novel-reasoning"], difficulty="easy"
        )
        session_before = await manager.get_session(session_id)
        assert session_before is not None
        issued_at = session_before["start_time"]
        assert isinstance(issued_at, float)

        novel_challenges = challenges.get("novel-reasoning", {}).get("challenges", {})
        round_answers: dict[str, Any] = {
            "challenges": {name: {"test_outputs": []} for name in novel_challenges}
        }
        await manager.submit_round_answer(session_id, 1, round_answers)

        session_after = await manager.get_session(session_id)
        assert session_after is not None
        assert session_after["start_time"] == issued_at

    @pytest.mark.asyncio
    async def test_submit_round_tracks_current_round(
        self, manager: SessionManager
    ) -> None:
        session_id, challenges, _ = await manager.create_session(
            user_id="user1", suites=["novel-reasoning"], difficulty="easy"
        )
        novel_challenges = challenges.get("novel-reasoning", {}).get("challenges", {})
        round_answers: dict[str, Any] = {
            "challenges": {name: {"test_outputs": []} for name in novel_challenges}
        }

        await manager.submit_round_answer(session_id, 1, round_answers)
        session = await manager.get_session(session_id)
        assert session is not None
        assert session["current_round"] == 1

        await manager.submit_round_answer(session_id, 2, round_answers)
        session = await manager.get_session(session_id)
        assert session is not None
        assert session["current_round"] == 2

    @pytest.mark.asyncio
    async def test_submit_round_returns_time_remaining(
        self, manager: SessionManager
    ) -> None:
        session_id, challenges, _ = await manager.create_session(
            user_id="user1", suites=["novel-reasoning"], difficulty="easy"
        )
        novel_challenges = challenges.get("novel-reasoning", {}).get("challenges", {})
        round_answers: dict[str, Any] = {
            "challenges": {name: {"test_outputs": []} for name in novel_challenges}
        }

        result = await manager.submit_round_answer(session_id, 1, round_answers)
        assert "time_remaining_ms" in result
        assert result["time_remaining_ms"] >= 0

    @pytest.mark.asyncio
    async def test_submit_round_returns_errors_list(
        self, manager: SessionManager
    ) -> None:
        session_id, challenges, _ = await manager.create_session(
            user_id="user1", suites=["novel-reasoning"], difficulty="easy"
        )
        novel_challenges = challenges.get("novel-reasoning", {}).get("challenges", {})
        round_answers: dict[str, Any] = {
            "challenges": {name: {"test_outputs": []} for name in novel_challenges}
        }

        result = await manager.submit_round_answer(session_id, 1, round_answers)
        assert "errors" in result
        assert isinstance(result["errors"], list)
        # Errors list should be capped at 10
        assert len(result["errors"]) <= 10

    @pytest.mark.asyncio
    async def test_get_result_with_no_start_time_returns_zero_elapsed(
        self, manager: SessionManager, fake_redis: FakeRedis
    ) -> None:
        # Inject a completed session with start_time=None
        session_data = {
            "session_id": "test-nostart",
            "user_id": "user1",
            "entity_id": None,
            "suites": ["adversarial"],
            "difficulty": "standard",
            "status": SessionStatus.COMPLETED.value,
            "created_at": "2026-01-01T00:00:00+00:00",
            "expires_at": "2026-01-01T00:05:00+00:00",
            "time_budget_ms": 30000,
            "start_time": None,
            "current_round": 0,
            "suites_completed": ["adversarial"],
            "suite_results": {"adversarial": {"passed": True, "score": 0.9}},
            "round_data": [],
        }
        await _inject_session(fake_redis, "test-nostart", session_data)

        result = await manager.get_result("test-nostart")
        assert result is not None
        assert result["elapsed_ms"] == 0

    @pytest.mark.asyncio
    async def test_resolve_suites_unknown_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown suites"):
            SessionManager._resolve_suites(["not-a-suite"])

    @pytest.mark.asyncio
    async def test_resolve_suites_multiple_unknown_lists_all(self) -> None:
        with pytest.raises(ValueError, match="Unknown suites.*fake1.*fake2"):
            SessionManager._resolve_suites(["fake1", "fake2"])

    @pytest.mark.asyncio
    async def test_cancel_removes_from_active_set(
        self, manager: SessionManager, fake_redis: FakeRedis
    ) -> None:
        session_id, _, _ = await manager.create_session(
            user_id="user1", suites=["adversarial"]
        )
        active_key = _rate_key("user1", "active")

        # Should be in active set
        assert session_id in fake_redis._sets.get(active_key, set())

        # Cancel
        await manager.cancel_session(session_id, "user1")

        # Should be removed from active set
        assert session_id not in fake_redis._sets.get(active_key, set())

    @pytest.mark.asyncio
    async def test_session_metadata_fields(self, manager: SessionManager) -> None:
        session_id, _, meta = await manager.create_session(
            user_id="user1", suites=["adversarial"], entity_id="ent-1"
        )
        assert meta["session_id"] == session_id
        assert meta["user_id"] == "user1"
        assert meta["entity_id"] == "ent-1"
        assert meta["status"] == SessionStatus.CHALLENGES_GENERATED.value
        assert isinstance(meta["start_time"], float)
        assert meta["current_round"] == 0
        assert meta["suites_completed"] == []
        assert meta["suite_results"] == {}
        assert meta["round_data"] == []
        assert "created_at" in meta
        assert "expires_at" in meta

    @pytest.mark.asyncio
    async def test_unknown_suite_in_generators_raises(
        self, manager: SessionManager, fake_redis: FakeRedis
    ) -> None:
        # This tests the ValueError("Unknown suite: {suite}") path by injecting
        # a valid suite name that bypasses _resolve_suites but is not in generators.
        # Since SUITE_NAMES includes all known suites, the only way to reach this
        # is if _resolve_suites is bypassed. The code path is covered by the
        # existing test_create_session_invalid_suite in test_mettle_api.py,
        # but we verify the resolve_suites check catches it first.
        with pytest.raises(ValueError, match="Unknown suites"):
            await manager.create_session(user_id="user1", suites=["made-up-suite"])

        assert await fake_redis.scard(_rate_key("user1", "active")) == 0
        assert await fake_redis.get(_rate_key("user1", "hourly")) is None

    @pytest.mark.asyncio
    async def test_generation_failure_releases_reserved_quota(
        self,
        manager: SessionManager,
        fake_redis: FakeRedis,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def fail_generation():
            raise RuntimeError("generation failed")

        monkeypatch.setattr(
            "mettle.session_manager.ChallengeAdapter.generate_adversarial",
            fail_generation,
        )

        with pytest.raises(RuntimeError, match="generation failed"):
            await manager.create_session(user_id="user1", suites=["adversarial"])

        assert await fake_redis.scard(_rate_key("user1", "active")) == 0
        assert await fake_redis.get(_rate_key("user1", "hourly")) == "0"

    @pytest.mark.asyncio
    async def test_submit_round_with_flat_answers_dict(
        self, manager: SessionManager
    ) -> None:
        """Test that answers without a 'challenges' wrapper are handled."""
        session_id, challenges, _ = await manager.create_session(
            user_id="user1", suites=["novel-reasoning"], difficulty="easy"
        )
        novel_challenges = challenges.get("novel-reasoning", {}).get("challenges", {})
        # Submit answers as a flat dict (no 'challenges' key)
        flat_answers: dict[str, Any] = {
            name: {"test_outputs": []} for name in novel_challenges
        }

        result = await manager.submit_round_answer(session_id, 1, flat_answers)
        assert "accuracy" in result
        assert "round_num" in result
        assert result["round_num"] == 1

    @pytest.mark.asyncio
    async def test_submit_round_rejects_non_object_nested_answers(
        self, manager: SessionManager
    ) -> None:
        session_id, challenges, _ = await manager.create_session(
            user_id="user1", suites=["novel-reasoning"], difficulty="easy"
        )
        names = list(challenges["novel-reasoning"]["challenges"])
        malformed = {"challenges": {name: "not-an-object" for name in names}}

        with pytest.raises(ValueError, match="must be objects"):
            await manager.submit_round_answer(session_id, 1, malformed)


class TestCompletionQuotaPersistenceOrdering:
    """Completion failures must retain the conservative active reservation."""

    @pytest.mark.asyncio
    async def test_single_shot_persistence_failure_keeps_active_reservation(
        self,
        manager: SessionManager,
        fake_redis: FakeRedis,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        session_id, _, _ = await manager.create_session(
            user_id="single-order", suites=["adversarial"]
        )

        async def fail_setex(key: str, ttl: int, value: str) -> None:
            raise ConnectionError("simulated completed-state write failure")

        monkeypatch.setattr(fake_redis, "setex", fail_setex)
        with pytest.raises(ConnectionError, match="completed-state write failure"):
            await manager.verify_single_shot(session_id, "adversarial", {})

        assert session_id in fake_redis._sets[_rate_key("single-order", "active")]

    @pytest.mark.asyncio
    async def test_multi_round_persistence_failure_keeps_active_reservation(
        self,
        manager: SessionManager,
        fake_redis: FakeRedis,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        session_id, challenges, _ = await manager.create_session(
            user_id="multi-order",
            suites=[MULTI_ROUND_SUITE],
            difficulty="easy",
        )
        names = challenges[MULTI_ROUND_SUITE]["challenges"]
        submitted: dict[str, Any] = {"challenges": {name: {} for name in names}}
        await manager.submit_round_answer(session_id, 1, submitted)

        async def fail_setex(key: str, ttl: int, value: str) -> None:
            raise ConnectionError("simulated completed-state write failure")

        monkeypatch.setattr(fake_redis, "setex", fail_setex)
        with pytest.raises(ConnectionError, match="completed-state write failure"):
            await manager.submit_round_answer(session_id, 2, submitted)

        assert session_id in fake_redis._sets[_rate_key("multi-order", "active")]


@pytest.mark.asyncio
async def test_generation_and_storage_do_not_spend_the_response_window(
    manager: SessionManager, fake_redis: FakeRedis, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 100.0

    async def delayed_generator():
        nonlocal now
        now += 12
        return {}, {}

    monkeypatch.setattr(session_manager_module.time, "time", lambda: now)
    monkeypatch.setattr(session_manager_module, "llm_available", lambda: True)
    monkeypatch.setattr(
        "mettle.llm_challenges.generate_llm_challenges", delayed_generator
    )
    sid, _, meta = await manager.create_session(
        "user1", [LLM_DYNAMIC_SUITE], allow_third_party_llm=True
    )
    assert meta["start_time"] == 112
    assert datetime.fromisoformat(meta["created_at"]).timestamp() == 112
    assert fake_redis._ttls[_key(sid)] == ACTIVE_SESSION_TTL - 12
    assert (
        datetime.fromisoformat(meta["expires_at"]).timestamp()
        == 100 + ACTIVE_SESSION_TTL
    )

    sid, _, meta = await manager.create_session("user1", ["native"])
    now += meta["time_budget_ms"] / 1000
    original = manager.get_session

    async def delayed_read(session_id: str):
        nonlocal now
        now += 1
        return await original(session_id)

    monkeypatch.setattr(manager, "get_session", delayed_read)
    accepted = await manager.verify_single_shot(sid, "native", {})
    assert accepted["snapshot"]["elapsed_ms"] == meta["time_budget_ms"]
    assert not {"user_id", "vcp_token", "suite_results"} & accepted["snapshot"].keys()


@pytest.mark.asyncio
async def test_round_received_before_issuance_cannot_advance(
    manager: SessionManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 100.0
    monkeypatch.setattr(session_manager_module.time, "time", lambda: now)
    sid, challenges, _ = await manager.create_session(
        "user1", [MULTI_ROUND_SUITE], "easy"
    )
    answers: dict[str, dict[str, Any]] = {
        key: {} for key in challenges[MULTI_ROUND_SUITE]["challenges"]
    }
    now = 103.0
    first = await manager.submit_round_answer(sid, 1, answers, received_at=101.0)
    assert first["snapshot"]["current_round"] == 1
    assert first["time_remaining_ms"] == 42_000
    with pytest.raises(ValueError, match="before round issuance"):
        await manager.submit_round_answer(sid, 2, answers, received_at=102.0)
    now = 103.5
    final = await manager.submit_round_answer(sid, 2, answers)
    assert final["snapshot"]["status"] == "completed"
    feedback = await manager.get_round_feedback(sid, 2)
    assert feedback and feedback["response_time_ms"] == 500


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [None, "2026-12-26", "unknown"])
async def test_old_session_cannot_mix_scoring_policies(
    manager: SessionManager, fake_redis: FakeRedis, version: str | None
) -> None:
    sid, _, meta = await manager.create_session("user1", ["native", MULTI_ROUND_SUITE])
    assert meta.pop("suite_policy_version") == SUITE_POLICY_VERSION
    if version:
        meta["suite_policy_version"] = version
    await _inject_session(fake_redis, sid, meta)
    with pytest.raises(ValueError, match="Start a new session"):
        await manager.verify_single_shot(sid, "native", {})
    with pytest.raises(ValueError, match="Start a new session"):
        await manager.submit_round_answer(sid, 1, {})
    assert await manager.get_session(sid) == meta


@pytest.mark.asyncio
async def test_overlapping_suites_return_each_committed_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.test_session_recovery import LockableRedis

    redis = LockableRedis()
    slow = SessionManager(redis)
    fast = SessionManager(redis)
    sid, _, meta = await slow.create_session("owner", ["adversarial", "native"])
    first_read = asyncio.Event()
    resume = asyncio.Event()
    read = slow._owned_session

    async def pause_once(*args: Any):
        session = await read(*args)
        if not first_read.is_set():
            first_read.set()
            await resume.wait()
        return session

    monkeypatch.setattr(slow, "_owned_session", pause_once)
    pending = asyncio.create_task(
        slow.verify_single_shot(sid, "native", {}, received_at=meta["start_time"] + 1)
    )
    await asyncio.wait_for(first_read.wait(), 2)
    first = await fast.verify_single_shot(
        sid, "adversarial", {}, received_at=meta["start_time"] + 2
    )
    resume.set()
    final = await pending
    assert first["snapshot"]["suites_completed"] == ["adversarial"]
    assert final["snapshot"]["suites_completed"] == ["adversarial", "native"]
    assert final["snapshot"]["status"] == "completed"
    assert final["snapshot"]["elapsed_ms"] == 2000


@pytest.mark.asyncio
async def test_expiry_read_preserves_timely_request_waiting_for_auth(
    fake_redis: FakeRedis, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 100.0
    monkeypatch.setattr(session_manager_module.time, "time", lambda: now)
    writer = SessionManager(fake_redis)
    reader = SessionManager(fake_redis)
    sid, _, meta = await writer.create_session("owner", ["native"])
    received_at = now + meta["time_budget_ms"] / 1000
    now = received_at + 0.25
    stored = await reader.get_session(sid)
    assert stored
    expired = await reader.settle_time_budget(stored)
    assert expired["status"] == "expired"
    assert stored["status"] == "challenges_generated"
    with pytest.raises(ValueError, match="time budget exceeded"):
        await reader.verify_single_shot(sid, "native", {}, expected_user_id="owner")
    assert await reader.get_session_answers(sid) is not None
    assert await reader.get_session(sid) == stored
    result = await writer.verify_single_shot(
        sid, "native", {}, expected_user_id="owner", received_at=received_at
    )
    assert result["snapshot"]["status"] == "completed"
    assert result["snapshot"]["elapsed_ms"] == meta["time_budget_ms"]


@pytest.mark.asyncio
async def test_remaining_round_time_accounts_for_session_cap_and_persistence(
    manager: SessionManager, fake_redis: FakeRedis, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 100.0
    monkeypatch.setattr(session_manager_module.time, "time", lambda: now)
    sid, challenges, meta = await manager.create_session(
        "owner", [MULTI_ROUND_SUITE], "easy"
    )
    meta["time_budget_ms"] = 4000
    await _inject_session(fake_redis, sid, meta)
    original = manager._write_session

    async def delayed_write(*args: Any):
        nonlocal now
        await original(*args)
        now += 0.5

    monkeypatch.setattr(manager, "_write_session", delayed_write)
    answers: dict[str, dict[str, Any]] = {
        key: {} for key in challenges[MULTI_ROUND_SUITE]["challenges"]
    }
    now = 103.0
    first = await manager.submit_round_answer(sid, 1, answers, received_at=101.0)
    assert first["time_remaining_ms"] == 500
    assert first["snapshot"]["elapsed_ms"] == 3500
    now = 104.0
    final = await manager.submit_round_answer(sid, 2, answers)
    assert final["time_remaining_ms"] == 0
    assert final["snapshot"]["elapsed_ms"] == 4000
