"""Redis authority for the public legacy verification-session API.

The legacy endpoints predate the v2 Redis state machine.  This store keeps their
wire contract intact while making session progress safe across API workers.  A
short, token-owned Redis lock serializes each mutation; the session payload is
written as one value so readers see either the old or new state, never a partial
transition.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import secrets
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator

from mettle.models import MettleSession

logger = logging.getLogger(__name__)

LEGACY_SESSION_TTL_SECONDS = 1800
LEGACY_SESSION_LOCK_SECONDS = 30
LEGACY_SESSION_NAMESPACE = "mettle:legacy:session"

_LOCK_RELEASE_SCRIPT = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
  return redis.call('DEL', KEYS[1])
end
return 0
"""

_LOCK_RENEW_SCRIPT = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
  return redis.call('EXPIRE', KEYS[1], ARGV[2])
end
return 0
"""

# Checks the lock and writes in one step, so a request that lost its lock can never
# overwrite the one that took it. 0: the lock is gone. -1: the session is.
_LOCKED_SAVE_SCRIPT = """
if redis.call('GET', KEYS[2]) ~= ARGV[1] then
  return 0
end
if redis.call('SET', KEYS[1], ARGV[2], 'EX', ARGV[3], 'XX') then
  return 1
end
return -1
"""


class LegacySessionBusyError(RuntimeError):
    """Another worker currently owns the session mutation lock."""


class LegacySessionStateError(RuntimeError):
    """Redis rejected or returned malformed legacy-session state."""


@dataclass(frozen=True)
class LegacySessionRecord:
    """One authoritative legacy session and its active challenge clock."""

    session: MettleSession
    issued_at: float | None


def _key(session_id: str) -> str:
    return f"{LEGACY_SESSION_NAMESPACE}:{session_id}"


def _lock_key(session_id: str) -> str:
    return f"{_key(session_id)}:lock"


def _remaining_ttl(session: MettleSession) -> int:
    expires_at = session.started_at.timestamp() + LEGACY_SESSION_TTL_SECONDS
    return max(1, int(expires_at - time.time()))


def _serialize(record: LegacySessionRecord) -> str:
    return json.dumps(
        {
            "schema_version": 1,
            "session": record.session.model_dump(mode="json"),
            "issued_at": record.issued_at,
        },
        separators=(",", ":"),
        sort_keys=True,
    )


def _deserialize(raw: str | bytes) -> LegacySessionRecord:
    try:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        if not isinstance(raw, str):
            raise TypeError("session payload must be text or bytes")
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("session payload must be an object")
        if payload.get("schema_version") != 1:
            raise ValueError("unsupported schema version")
        issued_at = payload.get("issued_at")
        if issued_at is not None:
            if isinstance(issued_at, bool) or not isinstance(issued_at, (int, float)):
                raise ValueError("invalid issued_at timestamp")
            issued_at = float(issued_at)
            if not math.isfinite(issued_at) or issued_at < 0:
                raise ValueError("non-finite or negative issued_at timestamp")
        return LegacySessionRecord(
            session=MettleSession.model_validate(payload["session"]),
            issued_at=issued_at,
        )
    except (
        KeyError,
        TypeError,
        ValueError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        OverflowError,
        RecursionError,
    ) as exc:
        raise LegacySessionStateError("Malformed legacy session state") from exc


class LegacySessionStore:
    """Persist and serialize legacy session mutations through Redis.

    One instance serves one request, so it holds at most one lock at a time.
    """

    def __init__(self, redis_client: Any) -> None:
        self.redis = redis_client
        self._lock_token: str | None = None

    async def create(self, record: LegacySessionRecord) -> None:
        """Create a session without replacing an existing identifier."""
        created = await self.redis.set(
            _key(record.session.session_id),
            _serialize(record),
            ex=_remaining_ttl(record.session),
            nx=True,
        )
        if not created:
            raise LegacySessionStateError("Legacy session identifier collision")

    async def load(self, session_id: str) -> LegacySessionRecord | None:
        """Load current authoritative state, or ``None`` after expiry."""
        raw = await self.redis.get(_key(session_id))
        return None if raw is None else _deserialize(raw)

    async def save(self, record: LegacySessionRecord) -> None:
        """Replace a session only while it exists and its lock, if taken, is still held."""
        session_id = record.session.session_id
        value, ttl = _serialize(record), _remaining_ttl(record.session)
        if self._lock_token is None:
            saved = await self.redis.set(_key(session_id), value, ex=ttl, xx=True)
        else:
            outcome = await self.redis.eval(
                _LOCKED_SAVE_SCRIPT,
                2,
                _key(session_id),
                _lock_key(session_id),
                self._lock_token,
                value,
                ttl,
            )
            if int(outcome) == 0:
                raise LegacySessionStateError("Legacy session lock was lost")
            saved = int(outcome) == 1
        if not saved:
            raise LegacySessionStateError("Legacy session expired during update")

    async def delete(self, session_id: str) -> None:
        """Delete a session whose creation could not be fully committed."""
        await self.redis.delete(_key(session_id))

    @asynccontextmanager
    async def mutation(self, session_id: str) -> AsyncIterator[None]:
        """Hold the distributed, token-owned mutation lock for one transition."""
        token = secrets.token_urlsafe(24)
        lock_key = _lock_key(session_id)
        acquired = await self.redis.set(
            lock_key,
            token,
            ex=LEGACY_SESSION_LOCK_SECONDS,
            nx=True,
        )
        if not acquired:
            raise LegacySessionBusyError("Legacy session update already in progress")
        self._lock_token = token
        keeper = asyncio.create_task(self._keep_lock(lock_key, token))
        try:
            yield
        finally:
            self._lock_token = None
            keeper.cancel()
            try:
                # Started before anything else is awaited, so that a second
                # cancellation cannot leave the lock behind.
                await asyncio.shield(
                    self.redis.eval(_LOCK_RELEASE_SCRIPT, 1, lock_key, token)
                )
            except Exception as exc:
                # The token check and short TTL make expiry the safe fallback.
                # A release outage must not conceal an already committed answer.
                logger.error(
                    "legacy session lock release failed: %s",
                    type(exc).__name__,
                )
            await asyncio.gather(keeper, return_exceptions=True)

    async def _keep_lock(self, lock_key: str, token: str) -> None:
        """Renew a held lock while slow storage runs. ``save`` checks it still stands."""
        while True:
            await asyncio.sleep(max(1.0, LEGACY_SESSION_LOCK_SECONDS / 3))
            try:
                renewed = await self.redis.eval(
                    _LOCK_RENEW_SCRIPT,
                    1,
                    lock_key,
                    token,
                    LEGACY_SESSION_LOCK_SECONDS,
                )
            except Exception as exc:
                # The lease outlasts one missed renewal, so try again.
                logger.warning(
                    "legacy session lock renewal failed: %s", type(exc).__name__
                )
                continue
            if not renewed:
                logger.error("legacy session lock lost")
                return
