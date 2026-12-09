"""Session lifetime covers its own time budget, and an expired session stays expired."""

from __future__ import annotations

import json
import time

import pytest

from mettle.api_models import SessionStatus
from mettle.session_manager import ACTIVE_SESSION_TTL, SessionManager, _key, _rate_key
from tests.test_session_manager import FakeRedis


@pytest.fixture
def fake_redis() -> FakeRedis:
    return FakeRedis()


@pytest.fixture
def manager(fake_redis: FakeRedis) -> SessionManager:
    return SessionManager(fake_redis)


@pytest.mark.asyncio
async def test_expired_session_cannot_be_cancelled(
    manager: SessionManager, fake_redis: FakeRedis
) -> None:
    session_id, _, meta = await manager.create_session(
        user_id="user1", suites=["adversarial"]
    )
    session = await manager.get_session(session_id)
    assert session is not None
    session["start_time"] = time.time() - meta["time_budget_ms"] / 1000 - 1
    await fake_redis.setex(_key(session_id), ACTIVE_SESSION_TTL, json.dumps(session))
    with pytest.raises(ValueError, match="time budget exceeded"):
        await manager.verify_single_shot(session_id, "adversarial", {})
    expired = await manager.get_session(session_id)
    assert expired is not None and expired["status"] == SessionStatus.EXPIRED.value

    assert await manager.cancel_session(session_id, "user1") is False
    after = await manager.get_session(session_id)
    assert after is not None
    assert after["status"] == SessionStatus.EXPIRED.value
    assert after["ended_at"] == expired["ended_at"]


@pytest.mark.asyncio
async def test_session_outlives_its_time_budget(
    manager: SessionManager, fake_redis: FakeRedis
) -> None:
    session_id, _, meta = await manager.create_session(
        user_id="user1", suites=["all"], difficulty="easy"
    )
    budget_s = meta["time_budget_ms"] / 1000
    assert budget_s > ACTIVE_SESSION_TTL  # the case this test exists for
    assert fake_redis._ttls[_key(session_id)] >= budget_s
    assert fake_redis._ttls[_key(session_id, "answers")] >= budget_s
    lifetime = meta["expires_at"]
    created = meta["created_at"]
    from datetime import datetime

    span = (
        datetime.fromisoformat(lifetime) - datetime.fromisoformat(created)
    ).total_seconds()
    assert span >= budget_s
    # A later rewrite keeps the same absolute expiry instead of shortening it.
    assert SessionManager._remaining_active_ttl(meta) > ACTIVE_SESSION_TTL


@pytest.mark.asyncio
async def test_active_quota_slot_lives_as_long_as_the_session(
    manager: SessionManager, fake_redis: FakeRedis
) -> None:
    session_id, _, meta = await manager.create_session(
        user_id="user1", suites=["all"], difficulty="easy"
    )
    assert (
        fake_redis._ttls[_rate_key("user1", "active")]
        >= fake_redis._ttls[_key(session_id)]
    )


def test_production_quota_script_never_shortens_the_active_key() -> None:
    from mettle.session_manager import _RATE_RESERVATION_SCRIPT

    # A later short session must not cut the key under an earlier long one.
    assert "redis.call('TTL', KEYS[1])" in _RATE_RESERVATION_SCRIPT


@pytest.mark.asyncio
async def test_short_session_keeps_the_five_minute_lifetime(
    manager: SessionManager, fake_redis: FakeRedis
) -> None:
    session_id, _, meta = await manager.create_session(
        user_id="user1", suites=["adversarial"]
    )
    assert fake_redis._ttls[_key(session_id)] == ACTIVE_SESSION_TTL
    assert SessionManager._remaining_active_ttl(meta) <= ACTIVE_SESSION_TTL
