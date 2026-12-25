"""The session-quota and session-lock Lua scripts, run by a real Redis.

The other suites use an in-memory stand-in that cannot run Lua, so they cover the
fallback path only. Point ``METTLE_TEST_REDIS_URL`` at a disposable database.
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from collections.abc import AsyncIterator

import pytest
import redis.asyncio as redis_asyncio

from mettle import legacy_session_store
from mettle.legacy_session_store import (
    LegacySessionBusyError,
    LegacySessionRecord,
    LegacySessionStateError,
    LegacySessionStore,
)
from mettle.session_manager import (
    ACTIVE_SESSION_TTL,
    MAX_ACTIVE_SESSIONS_PER_USER,
    MAX_SESSIONS_PER_HOUR,
    SessionBusyError,
    SessionManager,
    SessionRateLimitError,
    _key,
    _rate_key,
)
from tests.test_legacy_session_store import _record, _session_key

REDIS_URL = os.environ.get("METTLE_TEST_REDIS_URL", "")
pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(not REDIS_URL, reason="METTLE_TEST_REDIS_URL is not set"),
]


@pytest.fixture
async def redis() -> AsyncIterator[redis_asyncio.Redis]:
    client = redis_asyncio.from_url(REDIS_URL, decode_responses=True)
    yield client
    await client.aclose()


@pytest.fixture
async def user(redis: redis_asyncio.Redis) -> AsyncIterator[str]:
    name = f"quota-test-{uuid.uuid4().hex}"
    yield name
    await redis.delete(_rate_key(name, "active"), _rate_key(name, "hourly"))


async def test_a_reservation_holds_one_slot_and_one_hourly_count(
    redis: redis_asyncio.Redis, user: str
) -> None:
    await SessionManager(redis)._reserve_rate_limits(user, "one")

    assert await redis.zrange(_rate_key(user, "active"), 0, -1) == ["one"]
    assert await redis.get(_rate_key(user, "hourly")) == "1"
    assert 0 < await redis.ttl(_rate_key(user, "hourly")) <= 3600


async def test_a_short_session_never_shortens_a_longer_ones_slot(
    redis: redis_asyncio.Redis, user: str
) -> None:
    manager = SessionManager(redis)
    await manager._reserve_rate_limits(user, "long", ttl=ACTIVE_SESSION_TTL + 105)
    await manager._reserve_rate_limits(user, "short", ttl=ACTIVE_SESSION_TTL)

    assert await redis.ttl(_rate_key(user, "active")) > ACTIVE_SESSION_TTL
    long_end = await redis.zscore(_rate_key(user, "active"), "long")
    short_end = await redis.zscore(_rate_key(user, "active"), "short")
    assert long_end is not None and short_end is not None
    assert long_end - short_end >= 104


async def test_a_refused_session_uses_no_quota(
    redis: redis_asyncio.Redis, user: str
) -> None:
    manager = SessionManager(redis)
    for index in range(MAX_ACTIVE_SESSIONS_PER_USER):
        await manager._reserve_rate_limits(user, f"session-{index}")

    with pytest.raises(SessionRateLimitError, match="Maximum active sessions"):
        await manager._reserve_rate_limits(user, "one-too-many")

    assert await redis.get(_rate_key(user, "hourly")) == str(
        MAX_ACTIVE_SESSIONS_PER_USER
    )


async def test_a_refused_session_is_told_when_the_first_slot_frees_itself(
    redis: redis_asyncio.Redis, user: str
) -> None:
    manager = SessionManager(redis)
    for index in range(MAX_ACTIVE_SESSIONS_PER_USER):
        # The last one reserved is the first one to end.
        ttl = ACTIVE_SESSION_TTL if index < MAX_ACTIVE_SESSIONS_PER_USER - 1 else 40
        await manager._reserve_rate_limits(user, f"session-{index}", ttl=ttl)

    with pytest.raises(SessionRateLimitError) as refused:
        await manager._reserve_rate_limits(user, "one-too-many")

    assert 1 <= refused.value.retry_after <= 40


async def test_a_slow_write_keeps_the_quick_session_lock(
    redis: redis_asyncio.Redis, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(legacy_session_store, "LEGACY_SESSION_LOCK_SECONDS", 3)
    session_id = f"lock-test-{uuid.uuid4().hex}"
    async with LegacySessionStore(redis).mutation(session_id):
        await asyncio.sleep(4)
        with pytest.raises(LegacySessionBusyError):
            async with LegacySessionStore(redis).mutation(session_id):
                pytest.fail("a second request took a lock that is still held")
    async with LegacySessionStore(redis).mutation(session_id):
        pass


async def test_a_quick_session_is_not_overwritten_after_its_lock_is_lost(
    redis: redis_asyncio.Redis,
) -> None:
    """The lock can vanish early, as when Redis fails over to a lagging replica."""
    record = _record(f"lock-test-{uuid.uuid4().hex}")
    session_id = record.session.session_id
    slow, quick = LegacySessionStore(redis), LegacySessionStore(redis)
    await slow.create(record)
    try:
        async with slow.mutation(session_id):
            await slow.save(record)
            await redis.delete(f"{_session_key(session_id)}:lock")
            async with quick.mutation(session_id):
                newer = LegacySessionRecord(session=record.session, issued_at=99.0)
                await quick.save(newer)
                with pytest.raises(LegacySessionStateError, match="lock was lost"):
                    await slow.save(record)
        assert await quick.load(session_id) == newer
        await quick.delete(session_id)
        async with quick.mutation(session_id):
            with pytest.raises(LegacySessionStateError, match="expired"):
                await quick.save(record)
        assert await redis.keys(f"{_session_key(session_id)}*") == []
    finally:
        await quick.delete(session_id)


async def test_an_authenticated_session_is_not_overwritten_after_its_lock_is_lost(
    redis: redis_asyncio.Redis, user: str
) -> None:
    manager = SessionManager(redis)
    session_id, _, _ = await manager.create_session(user, ["adversarial"])
    try:
        async with manager._session_lock(session_id):
            stale = await manager.get_session(session_id)
            assert stale is not None
            await redis.delete(_key(session_id, "lock"))
            cancelling = asyncio.create_task(manager.cancel_session(session_id, user))
            assert await cancelling is True
            with pytest.raises(SessionBusyError):
                await manager._write_session(session_id, stale, 60)
        kept = await manager.get_session(session_id)
        assert kept is not None and kept["status"] == "cancelled"
        assert await redis.ttl(_key(session_id)) > 60
        assert await redis.exists(_key(session_id, "lock")) == 0
    finally:
        await redis.delete(_key(session_id), _key(session_id, "answers"))


async def test_the_hourly_limit_applies_when_no_session_is_active(
    redis: redis_asyncio.Redis, user: str
) -> None:
    await redis.set(_rate_key(user, "hourly"), MAX_SESSIONS_PER_HOUR, ex=60)

    with pytest.raises(SessionRateLimitError, match="Hourly session limit"):
        await SessionManager(redis)._reserve_rate_limits(user, "late")

    assert await redis.zcard(_rate_key(user, "active")) == 0


async def test_slots_of_sessions_that_ran_out_are_reclaimed(
    redis: redis_asyncio.Redis, user: str
) -> None:
    ended = {
        f"ended-{index}": time.time() - 1
        for index in range(MAX_ACTIVE_SESSIONS_PER_USER)
    }
    await redis.zadd(_rate_key(user, "active"), ended)

    await SessionManager(redis)._reserve_rate_limits(user, "next")

    assert await redis.zrange(_rate_key(user, "active"), 0, -1) == ["next"]


async def test_releasing_twice_refunds_once(
    redis: redis_asyncio.Redis, user: str
) -> None:
    manager = SessionManager(redis)
    await manager._reserve_rate_limits(user, "kept")
    await manager._reserve_rate_limits(user, "failed")

    await manager._release_rate_reservation(user, "failed")
    await manager._release_rate_reservation(user, "failed")

    assert await redis.get(_rate_key(user, "hourly")) == "1"
    assert await redis.zrange(_rate_key(user, "active"), 0, -1) == ["kept"]
