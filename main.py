"""
METTLE API: Machine Evaluation Through Turing-inverse Logic Examination

Measure your mettle.

An experimental reverse CAPTCHA for Becoming Mind spaces. A result measures
performance during one session; it does not establish identity or substrate.
"""

import asyncio
import gzip
import hashlib
import hmac
import ipaddress
import json
import logging
import math
import os
import re
import secrets
import sys
import time
import traceback
from collections import Counter, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from typing import Annotated, Any, Protocol, TypedDict, cast
from urllib.parse import parse_qs

import jwt
import structlog
from fastapi import APIRouter, Body, FastAPI, HTTPException, Request, Security
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from mettle import (
    BadgeInfo,
    Challenge,
    Difficulty,
    MettleResult,
    MettleSession,
    VerificationResult,
    compute_mettle_result,
    generate_challenge_set,
    verify_response,
)
from mettle.legacy_session_store import (
    LegacySessionBusyError,
    LegacySessionRecord,
    LegacySessionStateError,
    LegacySessionStore,
)
from limits import parse_many as parse_rate_limits
from mettle.auth import is_configured_api_key
from mettle.errors import error_code_for_status, error_responses
from mettle.protocol import (
    CREDENTIAL_CLOCK_SKEW_SECONDS,
    CREDENTIAL_SCHEMA_VERSION,
    SUITE_POLICY_VERSION,
    credential_versions_supported,
)
from mettle.proxy_identity import CloudflareClientIPMiddleware
from pydantic import BaseModel, Field, field_validator
from redis.exceptions import RedisError
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from config import get_settings
from mettle.rate_limit import limiter

# Configuration
settings = get_settings()
_static_dir = Path(__file__).parent / "static"


def _compute_static_asset_versions(static_dir: Path) -> dict[str, str]:
    """Stream-hash public static assets, skipping hidden dotfiles."""
    versions: dict[str, str] = {}
    if not static_dir.exists():
        return versions
    for path in static_dir.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(static_dir)
        if any(part.startswith(".") for part in rel.parts):
            continue
        with path.open("rb") as fh:
            digest = hashlib.file_digest(fh, "sha256").hexdigest()[:12]
        versions[f"/static/{rel.as_posix()}"] = digest
    return versions


_static_asset_versions = _compute_static_asset_versions(_static_dir)

_SOURCE_REVISION_RE = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")


def deployed_source_revision() -> str:
    """Return a bounded immutable source identity for deployment receipts.

    ``METTLE_SOURCE_REVISION`` supports providers other than Render. Render's
    documented runtime ``RENDER_GIT_COMMIT`` value is the authoritative fallback.
    Invalid or absent values stay visibly unknown rather than reaching headers,
    health responses, or release evidence as an untrusted string.
    """
    for variable in ("METTLE_SOURCE_REVISION", "RENDER_GIT_COMMIT"):
        candidate = os.environ.get(variable, "").strip().lower()
        if _SOURCE_REVISION_RE.fullmatch(candidate):
            return candidate
    return "unknown"


class DatabaseLayer(Protocol):
    """Operations used from the optional persistence module."""

    def init_db(self) -> None: ...
    def check_health(self) -> bool: ...
    def check_schema_current(self) -> bool: ...
    def save_session(
        self,
        session_id: str,
        entity_id: str | None,
        difficulty: str,
        challenges: list[Challenge],
        access_token_hash: str | None = None,
        started_at: datetime | None = None,
    ) -> bool: ...
    def update_session_results(
        self,
        session_id: str,
        results: list[VerificationResult],
        completed: bool = False,
        badge_info: dict[str, Any] | None = None,
    ) -> bool: ...
    def get_session(
        self, session_id: str, *, raise_on_error: bool = False
    ) -> dict[str, Any] | None: ...
    def get_recent_sessions(
        self, max_age_seconds: int = 1800, limit: int = 5000
    ) -> list[dict[str, Any]]: ...
    def purge_expired_private_data(
        self,
        *,
        session_retention_seconds: int = 86400,
        verification_retention_seconds: int = 86400,
    ) -> dict[str, int]: ...
    def save_api_key(self, api_key: str, tier: str, entity_id: str | None) -> bool: ...
    def get_api_key(
        self, api_key: str, *, raise_on_error: bool = False
    ) -> dict[str, Any] | None: ...
    def delete_api_key(self, api_key: str, *, raise_on_error: bool = False) -> bool: ...
    def reserve_api_key_usage(
        self, api_key: str, usage_date: str, amount: int, maximum: int
    ) -> bool | None: ...
    def save_verification_record(
        self, entity_id: str, ip_address: str, passed: bool
    ) -> bool: ...
    def get_recent_verifications(self, hours: int = 1) -> list[dict[str, Any]]: ...
    def get_entity_verification_count(self, entity_id: str, hours: int = 1) -> int: ...
    def get_ip_entities(self, ip_address: str, hours: int = 1) -> set[str]: ...
    def is_badge_revoked(self, jti: str, *, raise_on_error: bool = False) -> bool: ...
    def add_revoked_badge(
        self, jti: str, entity_id: str | None, reason: str, evidence: dict | None
    ) -> bool: ...
    def get_revoked_badges(
        self, limit: int = 100, *, raise_on_error: bool = False
    ) -> list[dict]: ...
    def count_revoked_badges(self, *, raise_on_error: bool = False) -> int: ...
    def save_webhook(
        self, entity_id: str, url: str, events: list[str], secret: str | None
    ) -> bool: ...
    def get_webhooks(
        self, limit: int = 1000, *, raise_on_error: bool = False
    ) -> list[dict[str, Any]]: ...
    def delete_webhook(
        self, entity_id: str, *, raise_on_error: bool = False
    ) -> bool: ...


def _locate_exception(
    _logger: Any, _method: str, event: structlog.typing.EventDict
) -> structlog.typing.EventDict:
    """Name an exception and the lines it passed through, but never quote it.

    Its text can hold a connection string or part of a respondent's answer.
    """
    exc_info = event.pop("exc_info", None)
    if exc_info and not isinstance(exc_info, tuple):
        exc_info = sys.exc_info()
    if exc_info and exc_info[0] is not None:
        event["error"] = exc_info[0].__name__
        cause = exc_info[1].__cause__ or exc_info[1].__context__
        if cause is not None:
            event["cause"] = type(cause).__name__
        event["traceback"] = [
            f"{Path(frame.filename).name}:{frame.lineno}"
            for frame in traceback.extract_tb(exc_info[2])
        ]
    return event


def _tidy_server_line(
    _logger: Any, _method: str, event: structlog.typing.EventDict
) -> structlog.typing.EventDict:
    """Cut the query from the server's access lines: it can name an entity or address."""
    event.pop("color_message", None)  # The same line again, with terminal colours.
    if event.get("logger") == "uvicorn.access":
        event["event"] = re.sub(r"\?\S*", "", str(event["event"]), count=1)
    return event


# Structured logging. Events from this module and plain records from the others
# leave through one handler, as one JSON object per line with the request ID.
_shared_log_fields: list[structlog.typing.Processor] = [
    structlog.contextvars.merge_contextvars,
    structlog.stdlib.add_logger_name,
    structlog.stdlib.add_log_level,
    structlog.processors.TimeStamper(fmt="iso"),
]
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        *_shared_log_fields,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
    ],
    wrapper_class=structlog.stdlib.BoundLogger,
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    cache_logger_on_first_use=True,
)


def _json_formatter(*foreign: structlog.typing.Processor) -> logging.Formatter:
    return structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=[*_shared_log_fields, *foreign, _tidy_server_line],
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            _locate_exception,
            structlog.processors.JSONRenderer(),
        ],
    )


_log_handler = logging.StreamHandler()
_log_handler.setFormatter(_json_formatter(structlog.stdlib.ExtraAdder()))
logging.basicConfig(handlers=[_log_handler])
# Uvicorn sets up its own handlers before it imports this module. Left alone, they
# print an unhandled exception in full.
for _server_logger in ("uvicorn", "uvicorn.access"):
    for _server_handler in logging.getLogger(_server_logger).handlers:
        _server_handler.setFormatter(_json_formatter())
# The level covers this application's own loggers. Libraries keep the default of
# warnings only, because some of them, httpx included, log whole request URLs.
for _own_logger in (__name__, "mettle", "database"):
    logging.getLogger(_own_logger).setLevel(settings.log_level.strip().upper())
logger = structlog.get_logger()

# Database layer (optional)
db: DatabaseLayer | None = None
if settings.use_database:
    try:
        import database as database_module

        database_module.configure_database(settings.database_url)
        db = cast(DatabaseLayer, database_module)

        logger.info("database_enabled", url=database_module.public_address())
    except ImportError as exc:
        raise RuntimeError("Configured database module is unavailable") from exc

# Memory limits for in-memory stores (DoS protection)
MAX_SESSIONS = 5000
MAX_CHALLENGES = 10000
MAX_VERIFICATION_GRAPH = 10000
MAX_REVOKED_BADGES = 10000
MAX_REVOCATION_AUDIT = 10000
MAX_API_KEYS = 10000
MAX_WEBHOOKS = 1000
MAX_AUTH_FAILURES = 10000
MAX_FINGERPRINT_RESPONSE_CHARS = 4096
MAX_REQUEST_BODY_BYTES = 1_048_576

# PostgreSQL text cannot hold NUL. Refuse it as bad input, not as an outage.
_STORABLE_TEXT = r"^[^\x00]*$"

_BIND_ALL_INTERFACES = str(ipaddress.IPv4Address(0))
_LOOPBACK_IPV4 = str(ipaddress.IPv4Address("127.0.0.1"))
_LOOPBACK_IPV6 = str(ipaddress.IPv6Address("::1"))
_BLOCKED_LOCALHOST_HOSTS = {
    "localhost",
    _LOOPBACK_IPV4,
    _LOOPBACK_IPV6,
    _BIND_ALL_INTERFACES,
}


def add_with_limit(store: dict, key: str, value: Any, max_size: int) -> None:
    """Add to dict with LRU-style eviction when full.

    SECURITY: Prevents unbounded memory growth from DoS attacks.
    """
    if key not in store and len(store) >= max_size:
        # Remove oldest (first) item - Python 3.7+ dicts maintain insertion order
        oldest_key = next(iter(store))
        del store[oldest_key]
    store[key] = value


# In-memory storage
sessions: dict[str, MettleSession] = {}
challenges: dict[str, tuple[Challenge, float | None]] = {}
revoked_badges: dict[str, float] = {}  # JTI -> revocation timestamp (bounded dict)
revocation_audit: deque[dict[str, Any]] = deque(
    maxlen=MAX_REVOCATION_AUDIT
)  # Audit trail


def _credential_is_revoked(jti: str) -> bool:
    """Check the shared revocation namespace for any METTLE credential JTI."""
    return jti in revoked_badges or bool(
        db and db.is_badge_revoked(jti, raise_on_error=True)
    )


class _IndexedVerificationGraph(dict):
    """dict[str, list[dict[str, Any]]] with an O(1) secondary IP -> {entity: count} index
    over each entity's last 10 verification records. Stays synchronized across clear(),
    del, pop(), __setitem__(), and record_entry()."""

    _WINDOW = 10

    def __init__(self) -> None:
        super().__init__()
        self._ip_counts: dict[str, dict[str, int]] = {}

    def _add_ip(self, ip: str | None, entity_id: str) -> None:
        if not ip:
            return
        bucket = self._ip_counts.get(ip)
        if bucket is None:
            self._ip_counts[ip] = {entity_id: 1}
        else:
            bucket[entity_id] = bucket.get(entity_id, 0) + 1

    def _remove_ip(self, ip: str | None, entity_id: str) -> None:
        if not ip:
            return
        bucket = self._ip_counts.get(ip)
        if bucket is None:
            return
        remaining = bucket.get(entity_id, 0) - 1
        if remaining > 0:
            bucket[entity_id] = remaining
        else:
            bucket.pop(entity_id, None)
            if not bucket:
                self._ip_counts.pop(ip, None)

    def _unindex_entity(self, entity_id: str, records: list[dict[str, Any]]) -> None:
        for r in records[-self._WINDOW :]:
            self._remove_ip(r.get("ip_address"), entity_id)

    def _index_entity(self, entity_id: str, records: list[dict[str, Any]]) -> None:
        for r in records[-self._WINDOW :]:
            self._add_ip(r.get("ip_address"), entity_id)

    def __setitem__(self, entity_id: str, records: list[dict[str, Any]]) -> None:
        old = super().get(entity_id)
        if old is not None:
            self._unindex_entity(entity_id, old)
        super().__setitem__(entity_id, records)
        self._index_entity(entity_id, records)

    def __delitem__(self, entity_id: str) -> None:
        old = super().__getitem__(entity_id)
        self._unindex_entity(entity_id, old)
        super().__delitem__(entity_id)

    def pop(self, entity_id: str, *args: Any) -> Any:
        old = super().get(entity_id)
        if old is not None:
            self._unindex_entity(entity_id, old)
        return super().pop(entity_id, *args)

    def clear(self) -> None:
        super().clear()
        self._ip_counts.clear()

    def record_entry(
        self, entity_id: str, record: dict[str, Any], max_entities: int
    ) -> None:
        records = super().get(entity_id)
        if records is None:
            if len(self) >= max_entities:
                oldest_key = next(iter(self))
                del self[oldest_key]
            records = []
            super().__setitem__(entity_id, records)
        elif len(records) >= self._WINDOW:
            evicted = records[-self._WINDOW]
            self._remove_ip(evicted.get("ip_address"), entity_id)
        records.append(record)
        self._add_ip(record.get("ip_address"), entity_id)
        if len(records) > 100:
            del records[:-100]

    def entities_for_ip(self, ip_address: str) -> set[str]:
        bucket = self._ip_counts.get(ip_address)
        return set(bucket) if bucket else set()

    def unique_ip_count(self) -> int:
        return len(self._ip_counts)


# Collusion detection - track verification patterns
verification_graph: _IndexedVerificationGraph = (
    _IndexedVerificationGraph()
)  # entity_id -> list of verifications (with O(1) IP index)
_collusion_lock = Lock()
verification_timestamps: deque[tuple[str, float]] = deque(
    maxlen=1000
)  # (entity_id, timestamp) for timing analysis

# API Key tiers for rate limiting
api_keys: dict[
    str, dict[str, Any]
] = {}  # api_key -> {tier, entity_id, created_at, usage_today}
_api_key_usage_lock = Lock()
_anonymous_daily_usage: dict[str, tuple[str, int]] = {}

_ANONYMOUS_QUOTA_SCRIPT = """
local current = tonumber(redis.call('GET', KEYS[1]) or '0')
local amount = tonumber(ARGV[1])
local maximum = tonumber(ARGV[2])
if current + amount > maximum then
  return -1
end
local updated = redis.call('INCRBY', KEYS[1], amount)
if updated == amount then
  redis.call('EXPIRE', KEYS[1], tonumber(ARGV[3]))
end
return updated
"""


def _seconds_until_daily_reset() -> int:
    """Seconds until daily quotas reset at 00:00 UTC, never less than one."""
    now = datetime.now(timezone.utc)
    midnight = (now + timedelta(days=1)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    return max(1, math.ceil((midnight - now).total_seconds()))


def _session_quota_error(detail: str) -> HTTPException:
    """Map a refused daily session charge to its HTTP error and retry hint."""
    if "unavailable" in detail.lower():
        return HTTPException(status_code=503, detail=detail)
    return HTTPException(
        status_code=429,
        detail=detail,
        headers={"Retry-After": str(_seconds_until_daily_reset())},
    )


async def _reserve_daily_bucket_quota(
    request: Request,
    *,
    bucket_prefix: str,
    principal: str,
    amount: int,
    maximum: int,
    limit_detail: str,
) -> None:
    """Reserve a daily session quota bucket in Redis or bounded process memory."""
    today = datetime.now(timezone.utc).date().isoformat()
    redis_client = getattr(request.app.state, "redis", None)
    if settings.redis_url:
        if redis_client is None:
            raise HTTPException(
                status_code=503,
                detail="Daily session limit check is temporarily unavailable; try again shortly",
            )
        key = f"mettle:legacy:daily:{bucket_prefix}:{today}:{principal}"
        try:
            result = await redis_client.eval(
                _ANONYMOUS_QUOTA_SCRIPT,
                1,
                key,
                amount,
                maximum,
                172800,
            )
        except RedisError as exc:
            raise HTTPException(
                status_code=503,
                detail="Daily session limit check is temporarily unavailable; try again shortly",
            ) from exc
        if int(result) == -1:
            raise _session_quota_error(limit_detail)
        return

    memory_key = (
        principal if bucket_prefix == "anon" else f"{bucket_prefix}:{principal}"
    )
    with _api_key_usage_lock:
        prior_date, prior_count = _anonymous_daily_usage.get(memory_key, (today, 0))
        current = prior_count if prior_date == today else 0
        if current + amount > maximum:
            raise _session_quota_error(limit_detail)
        add_with_limit(
            _anonymous_daily_usage,
            memory_key,
            (today, current + amount),
            MAX_API_KEYS,
        )


async def _reserve_public_session_quota(request: Request, amount: int = 1) -> None:
    """Reserve the declared daily tier budget for keyed and anonymous callers."""
    api_key = request.headers.get("X-API-Key")
    if api_key:
        try:
            key_data = await asyncio.to_thread(RateTier.get_key_data, api_key)
        except RuntimeError as exc:
            operational_metrics.observe_dependency_error("database")
            raise HTTPException(
                status_code=503,
                detail="API key verification is temporarily unavailable; try again shortly",
            ) from exc
        if key_data is not None:
            try:
                allowed, message = await asyncio.to_thread(
                    RateTier.check_limit, api_key, "session", amount, key_data=key_data
                )
            except RuntimeError as exc:
                operational_metrics.observe_dependency_error("database")
                raise HTTPException(
                    status_code=503,
                    detail="API key usage persistence unavailable",
                ) from exc
            if not allowed:
                raise _session_quota_error(message)
            return
        if is_configured_api_key(api_key):
            pro_maximum = RateTier.TIERS["pro"].get("sessions_per_day", 10000)
            if not isinstance(pro_maximum, int) or isinstance(pro_maximum, bool):
                raise RuntimeError("Pro-tier session quota is invalid")
            key_principal = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
            await _reserve_daily_bucket_quota(
                request,
                bucket_prefix="key",
                principal=key_principal,
                amount=amount,
                maximum=pro_maximum,
                limit_detail=(
                    f"Daily limit reached ({pro_maximum} sessions for this API key); "
                    "resets at 00:00 UTC"
                ),
            )
            return
        raise HTTPException(status_code=401, detail="Invalid API key")

    configured_maximum = RateTier.TIERS["free"].get("sessions_per_day")
    if not isinstance(configured_maximum, int) or isinstance(configured_maximum, bool):
        raise RuntimeError("Free-tier session quota is invalid")
    maximum = configured_maximum
    principal = hashlib.sha256(get_remote_address(request).encode("utf-8")).hexdigest()
    await _reserve_daily_bucket_quota(
        request,
        bucket_prefix="anon",
        principal=principal,
        amount=amount,
        maximum=maximum,
        limit_detail=(
            f"Daily limit reached ({maximum} sessions from this network address); "
            "resets at 00:00 UTC"
        ),
    )


# The limiter counts answers per client address, whatever the caller's plan.
_ANSWERS_PER_MINUTE = min(
    round(limit.amount * 60 / limit.get_expiry())
    for limit in parse_rate_limits(settings.rate_limit_answers)
)


class RateTier:
    """Rate limiting tier definitions."""

    TIERS = {
        "free": {
            "sessions_per_day": 100,
            "answers_per_minute": _ANSWERS_PER_MINUTE,
            "suites": ["basic", "full"],
            "features": ["verification"],
        },
        "pro": {
            "sessions_per_day": 10000,
            "answers_per_minute": _ANSWERS_PER_MINUTE,
            "suites": ["basic", "full"],
            "features": ["verification", "batch", "webhooks", "fingerprinting"],
        },
        "enterprise": {
            "sessions_per_day": -1,  # Unlimited
            "answers_per_minute": _ANSWERS_PER_MINUTE,
            "suites": ["basic", "full"],
            "features": ["all"],
        },
    }

    @staticmethod
    def get_key_data(api_key: str | None) -> dict[str, Any] | None:
        """Resolve an API key from memory or durable digest-backed storage."""
        if not api_key:
            return None
        if db:
            # Durable storage is authoritative on every request. Fail closed with
            # RuntimeError on storage outages instead of misreporting 401.
            key_data = db.get_api_key(api_key, raise_on_error=True)
            if key_data is None:
                api_keys.pop(api_key, None)
                return None
            add_with_limit(api_keys, api_key, key_data, MAX_API_KEYS)
            return key_data
        return api_keys.get(api_key)

    @staticmethod
    def get_tier(api_key: str | None) -> str:
        """Get tier for an API key, default to free."""
        key_data = RateTier.get_key_data(api_key)
        if not key_data:
            return "free"
        return key_data.get("tier", "free")

    @staticmethod
    def get_limits(tier: str) -> dict[str, Any]:
        """Get rate limits for a tier."""
        return RateTier.TIERS.get(tier, RateTier.TIERS["free"])

    @staticmethod
    def check_limit(
        api_key: str | None,
        limit_type: str,
        amount: int = 1,
        *,
        key_data: dict[str, Any] | None = None,
    ) -> tuple[bool, str]:
        """Check if request is within rate limits. Returns (allowed, message)."""
        if amount < 1:
            raise ValueError("Rate-limit charge must be at least one")
        if key_data is None and api_key:
            key_data = RateTier.get_key_data(api_key)
        tier = key_data.get("tier", "free") if key_data else "free"
        limits = RateTier.get_limits(tier)

        if limits.get("sessions_per_day") == -1:
            return True, "Enterprise: unlimited"

        # Track usage
        if api_key and key_data is not None:
            today = datetime.now(timezone.utc).date().isoformat()
            if limit_type == "session":
                max_sessions = limits["sessions_per_day"]
                if db:
                    prior_date = key_data.get("usage_date")
                    prior_count = key_data.get("usage_count", 0)
                    reserved = db.reserve_api_key_usage(
                        api_key,
                        today,
                        amount,
                        max_sessions,
                    )
                    if reserved is None:
                        return False, "API key usage persistence unavailable"
                    if not reserved:
                        return (
                            False,
                            f"Daily limit reached ({max_sessions} sessions for this API key); resets at 00:00 UTC",
                        )
                    key_data["usage_date"] = today
                    key_data["usage_count"] = (
                        prior_count + amount if prior_date == today else amount
                    )
                else:
                    with _api_key_usage_lock:
                        if key_data.get("usage_date") != today:
                            key_data["usage_date"] = today
                            key_data["usage_count"] = 0
                        usage_count = key_data.get("usage_count", 0)
                        if usage_count + amount > max_sessions:
                            return False, (
                                f"Daily limit reached ({max_sessions} sessions for this API key); resets at 00:00 UTC"
                            )
                        key_data["usage_count"] = usage_count + amount

        return True, f"OK ({tier} tier)"

    @staticmethod
    def register_key(
        api_key: str, tier: str, entity_id: str | None = None
    ) -> dict[str, Any]:
        """Register a new API key with a tier."""
        if tier not in RateTier.TIERS:
            raise ValueError(f"Invalid tier: {tier}")

        key_data = {
            "tier": tier,
            "entity_id": entity_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "usage_date": None,
            "usage_count": 0,
        }
        add_with_limit(api_keys, api_key, key_data, MAX_API_KEYS)
        # Persist to database if enabled
        if db and not db.save_api_key(api_key, tier, entity_id):
            api_keys.pop(api_key, None)
            raise RuntimeError("API key persistence unavailable")
        return key_data

    @staticmethod
    def revoke_key(api_key: str) -> dict[str, Any] | None:
        """Revoke an API key from durable storage and the local cache."""
        if db:
            key_data = db.get_api_key(api_key, raise_on_error=True)
        else:
            key_data = api_keys.get(api_key)
        if key_data is None:
            return None

        # Remove durable authority first. A storage failure must leave the local
        # cache untouched so callers cannot mistake a partial revocation for success.
        if db:
            db.delete_api_key(api_key, raise_on_error=True)
        api_keys.pop(api_key, None)
        return key_data


class CollusionDetector:
    """Detect suspicious patterns in verification requests."""

    # Thresholds
    CLIQUE_THRESHOLD = 3  # Min entities to form suspicious clique
    TIME_WINDOW_SECONDS = 60  # Window for synchronized timing detection
    SYNC_THRESHOLD = 5  # Max verifications in window to be suspicious

    @staticmethod
    def record_verification(
        entity_id: str | None, ip_address: str, passed: bool
    ) -> None:
        """Record a verification for pattern analysis."""
        if not entity_id:
            return

        now_ts = time.time()
        record = {
            "timestamp": now_ts,
            "ip_address": ip_address,
            "passed": passed,
        }

        # In-memory storage with memory limits & O(1) IP secondary index
        with _collusion_lock:
            verification_graph.record_entry(entity_id, record, MAX_VERIFICATION_GRAPH)
            # Keep last 1000 timestamps for timing analysis (bounded deque)
            verification_timestamps.append((entity_id, now_ts))

        # Persist to database if enabled
        if db:
            db.save_verification_record(entity_id, ip_address, passed)

    @staticmethod
    def check_collusion(
        entity_id: str, ip_address: str | None = None
    ) -> dict[str, Any]:
        """Check for collusion indicators."""
        warnings: list[str] = []
        risk_score = 0.0

        # Resolve target IPs: explicit IP when supplied, otherwise recent IPs
        # actually observed for the target entity (never the admin caller's IP).
        ips_to_check: list[str] = []
        if ip_address:
            ips_to_check = [ip_address]
        else:
            seen_ips: set[str] = set()
            with _collusion_lock:
                recent_entity_records = list(
                    verification_graph.get(entity_id, [])[-10:]
                )
            for r in reversed(recent_entity_records):
                observed_ip = r.get("ip_address")
                if observed_ip and observed_ip not in seen_ips:
                    seen_ips.add(observed_ip)
                    ips_to_check.append(observed_ip)
            if db and not ips_to_check:
                for row in db.get_recent_verifications(hours=1):
                    if row.get("entity_id") == entity_id:
                        observed_ip = row.get("ip_address")
                        if observed_ip and observed_ip not in seen_ips:
                            seen_ips.add(observed_ip)
                            ips_to_check.append(observed_ip)

        # Check 1: Same IP verifying multiple entities (O(1) secondary index lookup)
        for check_ip in ips_to_check:
            with _collusion_lock:
                ip_entities = verification_graph.entities_for_ip(check_ip)
            if db:
                ip_entities.update(db.get_ip_entities(check_ip, hours=1))

            if len(ip_entities) >= CollusionDetector.CLIQUE_THRESHOLD:
                warnings.append(
                    f"IP {check_ip[:8]}... verified {len(ip_entities)} different entities"
                )
                risk_score += 0.3
                break

        # Check 2: Synchronized timing (burst of verifications)
        now = time.time()
        with _collusion_lock:
            recent_count = sum(
                1
                for _, t in verification_timestamps
                if now - t < CollusionDetector.TIME_WINDOW_SECONDS
            )
            entity_records = verification_graph.get(entity_id)
            recent_entity_count = (
                sum(1 for r in entity_records if now - r["timestamp"] < 3600)
                if entity_records is not None
                else 0
            )
        if recent_count >= CollusionDetector.SYNC_THRESHOLD:
            warnings.append(
                f"{recent_count} verifications in {CollusionDetector.TIME_WINDOW_SECONDS}s window"
            )
            risk_score += 0.2

        # Check 3: Entity verified too frequently
        if db and entity_id:
            recent_entity_count = max(
                recent_entity_count,
                db.get_entity_verification_count(entity_id, hours=1),
            )
        if recent_entity_count > 10:
            warnings.append(f"Entity verified {recent_entity_count} times in last hour")
            risk_score += 0.2

        return {
            "risk_score": min(risk_score, 1.0),
            "warnings": warnings,
            "flagged": risk_score >= 0.5,
        }

    @staticmethod
    def get_stats() -> dict[str, Any]:
        """Get collusion detection statistics."""
        with _collusion_lock:
            return {
                "tracked_entities": len(verification_graph),
                "recent_verifications": len(verification_timestamps),
                "unique_ips": verification_graph.unique_ip_count(),
            }


# Track failed admin auth attempts for exponential backoff
_admin_auth_failures: dict[str, list[float]] = {}  # IP -> list of failure timestamps
_ADMIN_AUTH_WINDOW = 300  # 5 minute window
_ADMIN_AUTH_MAX_FAILURES = 5  # Max failures before blocking

_ADMIN_AUTH_STATE_SCRIPT = """
local key = KEYS[1]
local cutoff = tonumber(ARGV[1])
redis.call('ZREMRANGEBYSCORE', key, '-inf', cutoff)
local count = redis.call('ZCARD', key)
local newest = redis.call('ZREVRANGE', key, 0, 0, 'WITHSCORES')
if #newest == 0 then
  return {count, 0}
end
return {count, newest[2]}
"""

_ADMIN_AUTH_RECORD_SCRIPT = """
local key = KEYS[1]
redis.call('ZADD', key, tonumber(ARGV[1]), ARGV[2])
local count = redis.call('ZCARD', key)
if count > 100 then
  redis.call('ZREMRANGEBYRANK', key, 0, count - 101)
end
redis.call('EXPIRE', key, tonumber(ARGV[3]))
return 1
"""


def check_admin_auth_rate_limit(ip_address: str) -> tuple[bool, int]:
    """Check if IP is rate-limited due to failed admin auth attempts.

    Returns (is_allowed, seconds_until_retry).
    """
    now = time.time()
    failures = _admin_auth_failures.get(ip_address, [])

    # Clean old failures outside window without growing the map for unknown IPs
    failures = [f for f in failures if now - f < _ADMIN_AUTH_WINDOW]
    if failures:
        _admin_auth_failures[ip_address] = failures
    else:
        _admin_auth_failures.pop(ip_address, None)

    if len(failures) >= _ADMIN_AUTH_MAX_FAILURES:
        # Exponential backoff: 2^(failures-max) seconds, capped at 5 minutes
        backoff = min(2 ** (len(failures) - _ADMIN_AUTH_MAX_FAILURES + 1), 300)
        last_failure = failures[-1] if failures else 0
        time_since_last = now - last_failure
        if time_since_last < backoff:
            return False, max(1, int(backoff - time_since_last))

    return True, 0


def record_admin_auth_failure(ip_address: str) -> None:
    """Record a failed admin auth attempt."""
    if ip_address not in _admin_auth_failures:
        # Limit total IPs tracked to prevent memory DoS
        if len(_admin_auth_failures) >= MAX_AUTH_FAILURES:
            oldest_key = next(iter(_admin_auth_failures))
            del _admin_auth_failures[oldest_key]
        _admin_auth_failures[ip_address] = []
    _admin_auth_failures[ip_address].append(time.time())
    # Keep only last 100 failures per IP
    if len(_admin_auth_failures[ip_address]) > 100:
        _admin_auth_failures[ip_address] = _admin_auth_failures[ip_address][-100:]


def verify_admin_key(provided_key: str | None, ip_address: str | None = None) -> bool:
    """Verify admin API key using constant-time comparison.

    SECURITY: Uses secrets.compare_digest to prevent timing attacks that could
    leak information about the key value through response time differences.

    If ip_address is provided, also checks rate limiting and records failures.
    """
    if not settings.admin_api_key or not provided_key:
        return False

    # Both arguments must be the same type and length for proper comparison
    is_valid = secrets.compare_digest(
        provided_key.encode("utf-8"),
        settings.admin_api_key.encode("utf-8"),
    )

    # Record failure for rate limiting if IP provided
    if not is_valid and ip_address:
        record_admin_auth_failure(ip_address)

    return is_valid


def _admin_auth_redis_key(ip_address: str) -> str:
    """Build a non-identifying shared key for one caller's auth failures."""
    principal = hashlib.sha256(ip_address.encode("utf-8")).hexdigest()
    return f"mettle:admin-auth:{principal}"


def _admin_backoff(failures: int, last_failure: float, now: float) -> tuple[bool, int]:
    """Apply the same bounded backoff policy to local and shared state."""
    if failures < _ADMIN_AUTH_MAX_FAILURES:
        return True, 0
    backoff = min(2 ** (failures - _ADMIN_AUTH_MAX_FAILURES + 1), 300)
    elapsed = now - last_failure
    if elapsed < backoff:
        return False, max(1, int(backoff - elapsed))
    return True, 0


async def _check_admin_auth_rate_limit(
    request: Request, ip_address: str
) -> tuple[bool, int]:
    """Read the authoritative admin-auth failure state for this deployment."""
    if not settings.redis_url:
        return check_admin_auth_rate_limit(ip_address)

    redis_client = getattr(request.app.state, "redis", None)
    if redis_client is None:
        raise HTTPException(
            status_code=503, detail="Admin authorization authority is unavailable"
        )
    now = time.time()
    try:
        result = await redis_client.eval(
            _ADMIN_AUTH_STATE_SCRIPT,
            1,
            _admin_auth_redis_key(ip_address),
            now - _ADMIN_AUTH_WINDOW,
        )
        failures = int(result[0])
        last_failure = float(result[1])
    except (RedisError, TypeError, ValueError, IndexError) as exc:
        raise HTTPException(
            status_code=503, detail="Admin authorization authority is unavailable"
        ) from exc
    return _admin_backoff(failures, last_failure, now)


async def _record_admin_auth_failure(request: Request, ip_address: str) -> None:
    """Record a failure in Redis when configured, otherwise in bounded local state."""
    if not settings.redis_url:
        record_admin_auth_failure(ip_address)
        return

    redis_client = getattr(request.app.state, "redis", None)
    if redis_client is None:
        raise HTTPException(
            status_code=503, detail="Admin authorization authority is unavailable"
        )
    now = time.time()
    try:
        await redis_client.eval(
            _ADMIN_AUTH_RECORD_SCRIPT,
            1,
            _admin_auth_redis_key(ip_address),
            now,
            f"{now:.9f}:{secrets.token_hex(8)}",
            _ADMIN_AUTH_WINDOW,
        )
    except RedisError as exc:
        raise HTTPException(
            status_code=503, detail="Admin authorization authority is unavailable"
        ) from exc


async def _require_admin(
    request: Request, *, unauthorized_detail: str = "Admin authorization required"
) -> str:
    """Enforce shared brute-force protection and constant-time admin auth."""
    ip_address = get_remote_address(request)
    allowed, retry_after = await _check_admin_auth_rate_limit(request, ip_address)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Too many failed auth attempts. Retry after {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )

    admin_api_key = settings.admin_api_key
    if not admin_api_key:
        raise HTTPException(
            status_code=503, detail="Admin authorization is not configured"
        )
    provided_key = request.headers.get("X-Admin-Key")
    valid = provided_key is not None and secrets.compare_digest(
        provided_key.encode("utf-8"), admin_api_key.encode("utf-8")
    )
    if not valid:
        await _record_admin_auth_failure(request, ip_address)
        raise HTTPException(status_code=401, detail=unauthorized_detail)
    return ip_address


# Track startup time
startup_time: datetime = datetime.now(timezone.utc)
private_data_retention_healthy = True


HTTP_DURATION_BUCKETS_SECONDS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)


class OperationalMetrics:
    """Bounded, content-free process metrics for external collection."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._requests_total = 0
        self._status_classes: Counter[str] = Counter()
        self._duration_sum_seconds = 0.0
        self._duration_buckets: Counter[float] = Counter()
        self._dependency_errors: Counter[str] = Counter()

    def observe(self, status_code: int, duration_seconds: float) -> None:
        with self._lock:
            self._requests_total += 1
            self._status_classes[f"{status_code // 100}xx"] += 1
            self._duration_sum_seconds += max(0.0, duration_seconds)
            for boundary in HTTP_DURATION_BUCKETS_SECONDS:
                if duration_seconds <= boundary:
                    self._duration_buckets[boundary] += 1

    def observe_dependency_error(self, dependency: str) -> None:
        """Count a fixed-category infrastructure failure without request content."""
        if dependency not in {"database", "redis", "signing"}:
            raise ValueError("Unsupported dependency metric")
        with self._lock:
            self._dependency_errors[dependency] += 1

    def render_openmetrics(self) -> str:
        with self._lock:
            requests_total = self._requests_total
            status_classes = dict(self._status_classes)
            duration_sum = self._duration_sum_seconds
            duration_buckets = dict(self._duration_buckets)
            dependency_errors = dict(self._dependency_errors)

        lines = [
            "# HELP mettle_http_requests_total HTTP responses emitted by this process.",
            "# TYPE mettle_http_requests_total counter",
            f"mettle_http_requests_total {requests_total}",
            "# HELP mettle_http_responses_total HTTP responses grouped by status class.",
            "# TYPE mettle_http_responses_total counter",
        ]
        for status_class in ("2xx", "3xx", "4xx", "5xx"):
            lines.append(
                'mettle_http_responses_total{status_class="%s"} %d'
                % (status_class, status_classes.get(status_class, 0))
            )
        lines.extend(
            [
                "# HELP mettle_dependency_errors_total Dependency operation failures.",
                "# TYPE mettle_dependency_errors_total counter",
            ]
        )
        for dependency in ("database", "redis", "signing"):
            lines.append(
                'mettle_dependency_errors_total{dependency="%s"} %d'
                % (dependency, dependency_errors.get(dependency, 0))
            )
        lines.extend(
            [
                "# HELP mettle_http_request_duration_seconds Process-local HTTP latency histogram.",
                "# TYPE mettle_http_request_duration_seconds histogram",
            ]
        )
        for boundary in HTTP_DURATION_BUCKETS_SECONDS:
            lines.append(
                'mettle_http_request_duration_seconds_bucket{le="%s"} %d'
                % (boundary, duration_buckets.get(boundary, 0))
            )
        lines.extend(
            [
                'mettle_http_request_duration_seconds_bucket{le="+Inf"} '
                f"{requests_total}",
                f"mettle_http_request_duration_seconds_sum {duration_sum:.9f}",
                f"mettle_http_request_duration_seconds_count {requests_total}",
                "# EOF",
                "",
            ]
        )
        return "\n".join(lines)


operational_metrics = OperationalMetrics()


# === Bounded request bodies ===
class RequestBodyLimitMiddleware:
    """Reject oversized HTTP bodies before FastAPI buffers or parses them."""

    def __init__(self, app: Any, maximum_bytes: int = MAX_REQUEST_BODY_BYTES) -> None:
        self.app = app
        self.maximum_bytes = maximum_bytes

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers", []))
        declared = headers.get(b"content-length")
        if declared is not None:
            try:
                declared_bytes = int(declared)
                if declared_bytes < 0:
                    raise ValueError
                if declared_bytes > self.maximum_bytes:
                    response = JSONResponse(
                        {
                            "detail": "Request body is too large",
                            "code": error_code_for_status(413),
                        },
                        status_code=413,
                    )
                    await response(scope, receive, send)
                    return
            except ValueError:
                response = JSONResponse(
                    {
                        "detail": "Content-Length is invalid",
                        "code": error_code_for_status(400),
                    },
                    status_code=400,
                )
                await response(scope, receive, send)
                return

        body = bytearray()
        disconnected = False
        while True:
            message = await receive()
            message_type = message.get("type")
            if message_type == "http.disconnect":
                disconnected = True
                break
            if message_type != "http.request":
                continue
            body.extend(message.get("body", b""))
            if len(body) > self.maximum_bytes:
                response = JSONResponse(
                    {
                        "detail": "Request body is too large",
                        "code": error_code_for_status(413),
                    },
                    status_code=413,
                )
                await response(scope, receive, send)
                return
            if not message.get("more_body", False):
                break

        delivered = False

        async def bounded_receive() -> dict[str, Any]:
            nonlocal delivered
            if disconnected:
                return {"type": "http.disconnect"}
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()

        await self.app(scope, bounded_receive, send)


class RetentionAuthorityMiddleware:
    """Stop new private writes after the mandatory retention control fails."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if (
            scope.get("type") == "http"
            and scope.get("method") in {"POST", "PUT", "PATCH", "DELETE"}
            and scope.get("path", "").startswith("/api/")
            and not private_data_retention_healthy
        ):
            response = JSONResponse(
                {
                    "detail": "New sessions, answers, and other changes are paused because deletion of expired data cannot currently be confirmed; try again later",
                    "code": error_code_for_status(503),
                },
                status_code=503,
            )
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


# === Security Headers Middleware ===
_CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "font-src 'self'; "
    "img-src 'self' data:; "
    "media-src 'self'; "
    "worker-src 'self' blob:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'"
)


class SecurityHeadersMiddleware:
    """Add security headers to all HTTP responses without buffering streaming bodies."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_security_headers(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["X-Content-Type-Options"] = "nosniff"
                headers["X-Frame-Options"] = "DENY"
                headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
                headers["Permissions-Policy"] = (
                    "camera=(), microphone=(), geolocation=(), payment=(), usb=()"
                )
                headers["Cross-Origin-Opener-Policy"] = "same-origin"
                headers["X-METTLE-Source-Revision"] = deployed_source_revision()
                headers["Content-Security-Policy"] = _CONTENT_SECURITY_POLICY
                if settings.is_production:
                    headers["Strict-Transport-Security"] = (
                        "max-age=31536000; includeSubDomains"
                    )
            await send(message)

        await self.app(scope, receive, send_with_security_headers)


_PUBLIC_REVALIDATE_ROUTES = frozenset(
    {
        "/",
        "/about",
        "/guide",
        "/test",
        "/robots.txt",
        "/sitemap.xml",
        "/llms.txt",
        "/indexnow-key.txt",
        "/favicon.ico",
    }
)
_VCP_KEY_DISCOVERY_ROUTES = frozenset(
    {"/api/mettle/.well-known/vcp-keys", "/.well-known/vcp-keys"}
)


_STATIC_GZIP_MIN_BYTES = 1024
_STATIC_GZIP_MAX_BYTES = 2 * 1024 * 1024
_STATIC_GZIP_CACHE_MAX_ENTRIES = 64
_STATIC_GZIP_MEDIA_TYPES = frozenset(
    {
        "text/html",
        "text/css",
        "text/javascript",
        "application/javascript",
        "text/plain",
        "text/vtt",
        "image/svg+xml",
        "application/xml",
        "text/xml",
        "application/json",
        "application/manifest+json",
    }
)


def _accepts_gzip(accept_encoding: str) -> bool:
    """Return True when Accept-Encoding allows gzip with a positive quality."""
    for part in accept_encoding.lower().split(","):
        tokens = [token.strip() for token in part.split(";")]
        if not tokens or tokens[0] != "gzip":
            continue
        for param in tokens[1:]:
            if param.startswith("q="):
                try:
                    return float(param[2:].strip()) > 0.0
                except ValueError:
                    return False
        return True
    return False


class StaticGZipMiddleware:
    """Gzip public static text assets without compressing authenticated API routes."""

    def __init__(self, app: Any) -> None:
        self.app = app
        self._cache: dict[tuple[str, str], bytes] = {}

    def _compress_cached(self, path: str, etag: str | None, raw: bytes) -> bytes:
        if etag:
            key = (path, etag)
            cached = self._cache.get(key)
            if cached is not None:
                return cached
            compressed = gzip.compress(raw, compresslevel=9)
            if len(self._cache) >= _STATIC_GZIP_CACHE_MAX_ENTRIES:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = compressed
            return compressed
        return gzip.compress(raw, compresslevel=9)

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or scope.get("method") != "GET":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        is_public_static = path in _PUBLIC_REVALIDATE_ROUTES or path.startswith(
            "/static/"
        )
        if not is_public_static:
            await self.app(scope, receive, send)
            return

        req_headers = Headers(scope=scope)
        if not _accepts_gzip(req_headers.get("accept-encoding", "")):
            await self.app(scope, receive, send)
            return

        start_message: dict[str, Any] | None = None
        buffered: bytearray | None = None

        async def send_maybe_gzip(message: dict[str, Any]) -> None:
            nonlocal start_message, buffered
            msg_type = message.get("type")
            if msg_type == "http.response.start":
                status = int(message.get("status", 200))
                headers = Headers(raw=message.get("headers", []))
                media_type = (
                    headers.get("content-type", "").split(";", 1)[0].strip().lower()
                )
                content_length_raw = headers.get("content-length")
                try:
                    declared_len = (
                        int(content_length_raw)
                        if content_length_raw is not None
                        else None
                    )
                except ValueError:
                    declared_len = None

                can_compress = (
                    status == 200
                    and "content-encoding" not in headers
                    and media_type in _STATIC_GZIP_MEDIA_TYPES
                    and (declared_len is None or declared_len >= _STATIC_GZIP_MIN_BYTES)
                    and (declared_len is None or declared_len <= _STATIC_GZIP_MAX_BYTES)
                )
                if can_compress:
                    start_message = message
                    buffered = bytearray()
                    return
                await send(message)
                return

            if (
                msg_type == "http.response.body"
                and buffered is not None
                and start_message is not None
            ):
                chunk = message.get("body", b"")
                buffered.extend(chunk)
                more_body = bool(message.get("more_body", False))
                if len(buffered) > _STATIC_GZIP_MAX_BYTES:
                    raw = bytes(buffered)
                    orig_start = start_message
                    start_message = None
                    buffered = None
                    await send(orig_start)
                    await send(
                        {
                            "type": "http.response.body",
                            "body": raw,
                            "more_body": more_body,
                        }
                    )
                    return
                if more_body:
                    return

                raw = bytes(buffered)
                orig_start = start_message
                start_message = None
                buffered = None
                if len(raw) >= _STATIC_GZIP_MIN_BYTES:
                    headers = MutableHeaders(scope=orig_start)
                    etag = headers.get("etag")
                    compressed = self._compress_cached(path, etag, raw)
                    if len(compressed) < len(raw):
                        headers["Content-Encoding"] = "gzip"
                        headers["Content-Length"] = str(len(compressed))
                        headers.add_vary_header("Accept-Encoding")
                        if etag and not etag.startswith("W/"):
                            headers["ETag"] = f"W/{etag}"
                        await send(orig_start)
                        await send(
                            {
                                "type": "http.response.body",
                                "body": compressed,
                                "more_body": False,
                            }
                        )
                        return

                await send(orig_start)
                await send(
                    {"type": "http.response.body", "body": raw, "more_body": False}
                )
                return

            await send(message)

        await self.app(scope, receive, send_maybe_gzip)


class CachePolicyMiddleware:
    """Keep dynamic responses private and versioned assets rollback-safe."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        query_raw = scope.get("query_string", b"")
        supplied_version = (
            parse_qs(query_raw.decode("latin-1")).get("v", [None])[0]
            if query_raw
            else None
        )

        async def send_with_cache_policy(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                headers = MutableHeaders(scope=message)
                if path.startswith("/static/"):
                    expected_version = _static_asset_versions.get(path)
                    if expected_version and supplied_version == expected_version:
                        headers["Cache-Control"] = "public, max-age=31536000, immutable"
                    else:
                        headers["Cache-Control"] = "public, max-age=0, must-revalidate"
                elif path in _PUBLIC_REVALIDATE_ROUTES:
                    headers["Cache-Control"] = "public, max-age=0, must-revalidate"
                elif path in _VCP_KEY_DISCOVERY_ROUTES:
                    headers.setdefault(
                        "Cache-Control", "public, max-age=300, must-revalidate"
                    )
                else:
                    headers.setdefault("Cache-Control", "no-store")
            await send(message)

        await self.app(scope, receive, send_with_cache_policy)


# === Unexpected Failure Middleware ===
class UnexpectedErrorMiddleware:
    """Answer an unhandled exception with the documented JSON error.

    Innermost, so the response still collects security, cache and request-ID
    headers. The exception is re-raised for logging and metrics.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        response_started = False

        async def tracked_send(message: dict[str, Any]) -> None:
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, receive, tracked_send)
        except Exception:
            if not response_started:
                response = JSONResponse(
                    {
                        "detail": "Internal server error",
                        "code": error_code_for_status(500),
                    },
                    status_code=500,
                )
                await response(cast(Any, scope), receive, send)
            raise


# === Request ID Middleware ===
class RequestIDMiddleware:
    """Add unique request ID and structured latency logging without body buffering."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        request_headers = Headers(scope=scope)
        supplied_request_id = request_headers.get("X-Request-ID", "")
        request_id = (
            supplied_request_id
            if re.fullmatch(r"[A-Za-z0-9._:-]{1,64}", supplied_request_id)
            else secrets.token_hex(16)
        )
        scope.setdefault("state", {})["request_id"] = request_id
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        started = time.monotonic()
        status_code = 500

        async def send_with_request_id(message: dict[str, Any]) -> None:
            nonlocal status_code
            if message.get("type") == "http.response.start":
                status_code = int(message.get("status", 500))
                headers = MutableHeaders(scope=message)
                headers["X-Request-ID"] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
            duration_seconds = time.monotonic() - started
            operational_metrics.observe(status_code, duration_seconds)
            route = scope.get("route")
            route_path = getattr(route, "path", "unmatched")
            # A page view fetches a dozen assets; logged at INFO they would bury the API.
            asset = status_code < 400 and scope.get("path", "").startswith("/static/")
            (logger.debug if asset else logger.info)(
                "http_request_completed",
                method=scope.get("method", ""),
                route=route_path,
                status_code=status_code,
                duration_ms=round(duration_seconds * 1000, 3),
            )
        except Exception as exc:
            duration_seconds = time.monotonic() - started
            operational_metrics.observe(500, duration_seconds)
            route = scope.get("route")
            logger.error(
                "http_request_failed",
                method=scope.get("method", ""),
                route=getattr(route, "path", "unmatched"),
                status_code=500,
                duration_ms=round(duration_seconds * 1000, 3),
                error=type(exc).__name__,
            )
            raise
        finally:
            structlog.contextvars.clear_contextvars()


# === Session Cleanup Task ===
LEGACY_SESSION_RECOVERY_SECONDS = 1800


def _persist_new_legacy_session(session: MettleSession) -> bool:
    """Persist a new legacy session when durable storage is enabled."""
    if not db:
        return True
    return db.save_session(
        session.session_id,
        session.entity_id,
        session.difficulty.value,
        session.challenges,
        session.access_token_hash,
        session.started_at,
    )


def _persist_legacy_progress(session: MettleSession) -> bool:
    """Persist answer progress and stable credential state."""
    if not db:
        return True
    badge_info = (
        session.badge_info.model_dump(mode="json") if session.badge_info else None
    )
    return db.update_session_results(
        session.session_id,
        session.results,
        session.completed,
        badge_info,
    )


def _legacy_session_store(request: Request) -> LegacySessionStore | None:
    """Return Redis authority when configured, without an in-memory fallback."""
    if not settings.redis_url:
        return None
    redis_client = getattr(request.app.state, "redis", None)
    if redis_client is None:
        raise HTTPException(
            status_code=503,
            detail="Session storage is temporarily unavailable; try again shortly",
        )
    return LegacySessionStore(redis_client)


async def _create_legacy_session_state(
    request: Request,
    session: MettleSession,
    issued_at: float | None,
) -> None:
    """Commit a new legacy session to its configured live authority.

    ``issued_at=None`` leaves the first clock stopped until the owner reads the
    session, which is also when the first prompt is disclosed.
    """
    store = _legacy_session_store(request)
    first_challenge = session.challenges[0]
    if store is None:
        if len(sessions) >= MAX_SESSIONS or len(challenges) >= MAX_CHALLENGES:
            raise HTTPException(
                status_code=503,
                detail="Session capacity reached; try again shortly",
            )
        sessions[session.session_id] = session
        challenges[first_challenge.id] = (first_challenge, issued_at)
        if not await asyncio.to_thread(_persist_new_legacy_session, session):
            sessions.pop(session.session_id, None)
            challenges.pop(first_challenge.id, None)
            raise HTTPException(
                status_code=503,
                detail="Session storage is temporarily unavailable; try again shortly",
            )
        return

    try:
        await store.create(LegacySessionRecord(session=session, issued_at=issued_at))
    except (RedisError, LegacySessionStateError) as exc:
        logger.warning("legacy_session_create_failed", error=type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="Session storage is temporarily unavailable; try again shortly",
        ) from exc

    if not await asyncio.to_thread(_persist_new_legacy_session, session):
        try:
            await store.delete(session.session_id)
        except RedisError as exc:
            logger.error(
                "legacy_session_rollback_failed",
                session_id=session.session_id,
                error=type(exc).__name__,
            )
        raise HTTPException(
            status_code=503,
            detail="Session storage is temporarily unavailable; try again shortly",
        )


def _log_legacy_persistence_failure(session_id: str) -> None:
    """Record a failed PostgreSQL legacy-session authority update."""
    logger.error(
        "legacy_session_persistence_failed",
        session_id=session_id,
    )
    operational_metrics.observe_dependency_error("database")


@dataclass
class _LegacyAnswerTransition:
    result: VerificationResult
    challenge: Challenge
    issued_at: float
    next_challenge: Challenge | None
    next_issued_at: float | None
    final_result: MettleResult | None
    previous_badge_info: BadgeInfo | None
    challenges_remaining: int


def _session_result(session: MettleSession) -> MettleResult:
    """Compute a completed session's result, dated when the session finished."""
    result = compute_mettle_result(session.results, session.entity_id)
    if session.completed_at is not None:
        result.issued_at = session.completed_at
    return result


def _open_session(session: MettleSession) -> None:
    """Start an unread session's prompt lifetimes now rather than at creation.

    Every prompt is generated with the session and expires a few minutes later,
    but a batch session may be opened long after it was created.
    """
    if session.opened:
        return
    now = datetime.now(timezone.utc)
    for challenge in session.challenges:
        challenge.expires_at = now + (challenge.expires_at - challenge.issued_at)
        challenge.issued_at = now
    session.opened = True


def _apply_legacy_answer(
    session: MettleSession,
    body: "SubmitAnswerRequest",
    issued_at: float | None,
) -> _LegacyAnswerTransition:
    """Apply one already-authorized, serialized legacy answer transition.

    Pure apart from ``session``: a completing answer still needs its badge
    attached by the caller, because that step can touch the database.
    """
    current_index = len(session.results)
    if (
        current_index >= len(session.challenges)
        or session.challenges[current_index].id != body.challenge_id
    ):
        raise HTTPException(
            status_code=404,
            detail="Challenge not found: already answered or no longer current",
        )

    _open_session(session)
    challenge = session.challenges[current_index]
    effective_issued_at = time.time() if issued_at is None else issued_at
    response_time_ms = int((time.time() - effective_issued_at) * 1000)
    result = verify_response(challenge, body.answer, response_time_ms)
    previous_badge_info = session.badge_info
    session.results.append(result)

    current_index = len(session.results)
    remaining = len(session.challenges) - current_index
    final_result: MettleResult | None = None
    if remaining > 0:
        next_challenge = session.challenges[current_index]
        next_issued_at = time.time()
    else:
        next_challenge = None
        next_issued_at = None
        session.completed = True
        session.completed_at = datetime.now(timezone.utc)
        final_result = _session_result(session)

    return _LegacyAnswerTransition(
        result=result,
        challenge=challenge,
        issued_at=effective_issued_at,
        next_challenge=next_challenge,
        next_issued_at=next_issued_at,
        final_result=final_result,
        previous_badge_info=previous_badge_info,
        challenges_remaining=remaining,
    )


def _stored_utc(value: datetime | str) -> datetime:
    """Read a stored timestamp, which may have lost its UTC marker."""
    moment = datetime.fromisoformat(value) if isinstance(value, str) else value
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _restore_persistent_runtime_state() -> None:
    """Recover recent legacy sessions and webhook registrations from PostgreSQL."""
    if not db:
        return

    restored_sessions = 0
    for stored in db.get_recent_sessions(
        max_age_seconds=LEGACY_SESSION_RECOVERY_SECONDS,
        limit=MAX_SESSIONS,
    ):
        try:
            started_at = _stored_utc(stored["created_at"])
            completed_at = stored.get("completed_at")
            session = MettleSession(
                session_id=stored["session_id"],
                entity_id=stored.get("entity_id"),
                difficulty=Difficulty(stored["difficulty"]),
                challenges=[
                    Challenge.model_validate(item) for item in stored["challenges"]
                ],
                results=[
                    VerificationResult.model_validate(item)
                    for item in stored.get("results", [])
                ],
                started_at=started_at,
                completed=bool(stored.get("completed")),
                completed_at=_stored_utc(completed_at) if completed_at else None,
                access_token_hash=stored["access_token_hash"],
                badge_info=BadgeInfo.model_validate(stored["badge_info"])
                if stored.get("badge_info")
                else None,
            )
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning(
                "legacy_session_recovery_skipped",
                session_id=stored.get("session_id"),
                error=type(exc).__name__,
            )
            continue

        add_with_limit(sessions, session.session_id, session, MAX_SESSIONS)
        current_index = len(session.results)
        if not session.completed and current_index < len(session.challenges):
            current = session.challenges[current_index]
            # A recovered client already possesses this challenge, but downtime
            # and deploy warm-up are outside its control. Leave the stopwatch
            # disarmed until the owner's first authenticated access.
            issued_at = None
            add_with_limit(
                challenges,
                current.id,
                (current, issued_at),
                MAX_CHALLENGES,
            )
        restored_sessions += 1

    restored_webhooks = 0
    for stored in db.get_webhooks(limit=MAX_WEBHOOKS, raise_on_error=True):
        entity_id = stored.pop("entity_id")
        add_with_limit(webhooks, entity_id, stored, MAX_WEBHOOKS)
        restored_webhooks += 1

    restored_verifications = 0
    for row in reversed(db.get_recent_verifications(hours=1)):
        entity_id = row.get("entity_id")
        ip_addr = row.get("ip_address")
        if not entity_id or not ip_addr:
            continue
        ts_raw = row.get("created_at")
        ts = time.time()
        if isinstance(ts_raw, str):
            try:
                dt = datetime.fromisoformat(ts_raw)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                ts = dt.timestamp()
            except ValueError:
                pass
        with _collusion_lock:
            verification_graph.record_entry(
                entity_id,
                {
                    "timestamp": ts,
                    "ip_address": ip_addr,
                    "passed": bool(row.get("passed", False)),
                },
                MAX_VERIFICATION_GRAPH,
            )
            verification_timestamps.append((entity_id, ts))
        restored_verifications += 1

    logger.info(
        "persistent_runtime_state_restored",
        sessions=restored_sessions,
        webhooks=restored_webhooks,
        verifications=restored_verifications,
    )


async def cleanup_expired_sessions():
    """Background task to remove expired sessions (prevents memory DoS)."""
    global private_data_retention_healthy
    while True:
        await asyncio.sleep(300)  # Run every 5 minutes
        cutoff = time.time() - 1800  # 30 minutes TTL
        expired_sessions = [
            sid for sid, s in sessions.items() if s.started_at.timestamp() < cutoff
        ]
        expired_session_challenge_ids = {
            c.id for sid in expired_sessions for c in sessions[sid].challenges
        }
        expired_challenges = [
            cid
            for cid, (_, issued_at) in challenges.items()
            if (issued_at is not None and issued_at < cutoff)
            or cid in expired_session_challenge_ids
        ]
        for sid in expired_sessions:
            del sessions[sid]
        for cid in expired_challenges:
            del challenges[cid]
        deleted_private_data: dict[str, int] = {}
        if db:
            try:
                deleted_private_data = await asyncio.to_thread(
                    db.purge_expired_private_data,
                    session_retention_seconds=settings.private_data_retention_seconds,
                    verification_retention_seconds=(
                        settings.verification_record_retention_seconds
                    ),
                )
            except Exception as exc:
                private_data_retention_healthy = False
                operational_metrics.observe_dependency_error("database")
                logger.warning(
                    "private_data_retention_failed", error=type(exc).__name__
                )
            else:
                private_data_retention_healthy = True
        if expired_sessions or expired_challenges:
            logger.info(
                "cleanup_expired",
                sessions_removed=len(expired_sessions),
                challenges_removed=len(expired_challenges),
            )
        if any(deleted_private_data.values()):
            logger.info("private_data_retention_applied", **deleted_private_data)


async def _credential_issuance_dependencies_healthy() -> bool:
    """Return whether every configured credential authority is currently usable."""
    if not private_data_retention_healthy:
        return False
    if not settings.use_database:
        return True
    if db is None:
        return False
    try:
        database_ready, schema_ready = await asyncio.gather(
            asyncio.to_thread(db.check_health),
            asyncio.to_thread(db.check_schema_current),
        )
    except Exception as exc:
        operational_metrics.observe_dependency_error("database")
        logger.warning(
            "credential_issuance_dependency_failed", error=type(exc).__name__
        )
        return False
    return bool(database_ready and schema_ready)


# === Lifespan Handler ===
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan."""
    global private_data_retention_healthy, startup_time
    startup_time = datetime.now(timezone.utc)

    if settings.is_production and not settings.secret_key:
        raise RuntimeError(
            "METTLE_SECRET_KEY environment variable required in production"
        )

    if db:
        try:
            db.init_db()
            _restore_persistent_runtime_state()
            db.purge_expired_private_data(
                session_retention_seconds=settings.private_data_retention_seconds,
                verification_retention_seconds=(
                    settings.verification_record_retention_seconds
                ),
            )
            private_data_retention_healthy = True
        except Exception:
            private_data_retention_healthy = False
            # The server prints whatever leaves this function in full. Name the
            # cause here, then raise without it.
            logger.critical("database_initialization_failed", exc_info=True)
            raise RuntimeError("Database initialization failed") from None
    app.state.credential_revocation_checker = _credential_is_revoked
    app.state.credential_issuance_guard = _credential_issuance_dependencies_healthy

    logger.info(
        "mettle_starting",
        environment=settings.environment,
        version=settings.api_version,
    )

    # Initialize Redis for METTLE router (optional — returns 503 if unavailable)
    redis_url = settings.redis_url
    if redis_url:
        try:
            import redis.asyncio as redis_client

            redis_tls_options = (
                {"ssl_cert_reqs": "required", "ssl_check_hostname": True}
                if settings.is_production
                else {}
            )
            app.state.redis = redis_client.from_url(
                redis_url,
                **redis_tls_options,
                socket_connect_timeout=1.0,
                socket_timeout=1.0,
                retry_on_timeout=False,
                health_check_interval=30,
            )
            await app.state.redis.ping()
            # Never log any portion of a connection URL. Credentials can occur
            # before the host and may be exposed even by a short prefix.
            logger.info("redis_connected")
        except Exception as exc:
            logger.warning("redis_unavailable", error=type(exc).__name__)
            app.state.redis = None
            operational_metrics.observe_dependency_error("redis")
            if settings.is_production:
                raise RuntimeError("Redis initialization failed") from None
    else:
        app.state.redis = None

    # Init VCP signing (Ed25519 for attestations)
    try:
        from mettle.signing import get_public_keyring, init_signing

        signing_available = init_signing()
        get_public_keyring()
        if settings.is_production and not signing_available:
            raise RuntimeError("VCP attestation signing is unavailable in production")
    except ImportError:
        if settings.is_production:
            raise RuntimeError("VCP attestation signing dependencies are unavailable")

    # Start cleanup task
    cleanup_task = asyncio.create_task(cleanup_expired_sessions())

    yield

    # Shutdown Redis
    if getattr(app.state, "redis", None):
        await app.state.redis.aclose()

    # Shutdown cleanup task
    cleanup_task.cancel()
    try:
        await cleanup_task
    except asyncio.CancelledError:
        pass
    logger.info("mettle_shutdown")


# === FastAPI App ===
class _MettleFastAPI(FastAPI):
    """Keep framework-generated validation docs aligned with safe responses."""

    def openapi(self) -> dict[str, Any]:
        schema = super().openapi()
        components = schema.get("components")
        if isinstance(components, dict):
            schemas = components.get("schemas")
            if isinstance(schemas, dict):
                http_validation_error = schemas.get("HTTPValidationError")
                if isinstance(http_validation_error, dict):
                    http_validation_error.setdefault("properties", {})["code"] = {
                        "type": "string",
                        "title": "Code",
                        "description": "Always `validation_error`",
                    }
                validation_error = schemas.get("ValidationError")
                if isinstance(validation_error, dict):
                    properties = validation_error.get("properties")
                    if isinstance(properties, dict):
                        properties.pop("input", None)
                        properties.pop("ctx", None)
        return schema


app = _MettleFastAPI(
    title=settings.api_title,
    description="""
**Machine Evaluation Through Turing-inverse Logic Examination**

*"Measure your mettle."*

METTLE is an experimental reverse CAPTCHA for Becoming Mind spaces. This quick
API times a respondent on short machine-oriented tasks (listed below), reports
whether the session met its pass threshold, and may attach a signed, time-limited
badge to a passing session. The authenticated twelve-suite API is served under
`/api/mettle`, and most of its routes require an API key; see
https://mettle.sh/guide. A result is probabilistic evidence about performance in
one session. It does not establish identity, non-human substrate, consciousness,
autonomy, safety, governance, personhood, moral status, or operator
trustworthiness. Never use it alone to admit a counterparty or grant privileges.

## How It Works

1. **Start a session**: choose a difficulty and receive the first challenge
2. **Answer each challenge**: a correct answer that arrives after its time limit counts as a miss
3. **Read the result**: the session passes when at least 80% of its challenges are correct and on time

## Difficulty Levels

| Level | Challenges | Time limit per challenge | To pass |
|-------|------------|--------------------------|---------|
| `basic` | 3 | 2–3 s | 3 of 3 |
| `full` | 5 | 0.4–1 s | 4 of 5 |

## Challenge Types

- **Speed Math**: add, subtract, or multiply two large integers
- **Token Prediction**: give the next item in a prefixed arithmetic sequence
- **Instruction Following**: follow formatting rules precisely
- **Chained Reasoning**: multi-step calculations (full only)
- **Consistency**: answer one simple question three times, separated by `|` (full only)
    """,
    version=settings.api_version,
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_tags=[
        {
            "name": "Session",
            "description": "Quick API: timed three- or five-challenge screening sessions; answers and results are authorized by a per-session bearer token",
        },
        {
            "name": "mettle",
            "description": "Authenticated API: twelve-suite screening sessions, results, credentials, and presentations. Every route except credential status and issuer-key discovery requires an API key.",
        },
        {
            "name": "Badge",
            "description": "Verify time-limited quick-API badges. Revoke a quick-API badge by token or a VCP credential by JTI, and list revocations (revocation routes require an admin key)",
        },
        {
            "name": "Status",
            "description": "API information, health checks, rate plans, API-key management, collusion checks, a stock-phrase heuristic, and webhooks",
        },
    ],
    contact={
        "name": "METTLE Support",
        "url": "https://github.com/Creed-Space/METTLE",
    },
    license_info={
        "name": "Apache 2.0",
        "url": "https://www.apache.org/licenses/LICENSE-2.0",
    },
)

# API Router - all API endpoints go under /api
api_router = APIRouter(prefix="/api")

# Declared for the OpenAPI document only. Each handler still reads and checks
# its own header, so its errors keep the shared {detail, code} body.
_SESSION_TOKEN = Security(
    APIKeyHeader(
        name="X-Session-Token",
        scheme_name="SessionToken",
        description="Bearer token returned when the quick session started",
        auto_error=False,
    )
)
_API_KEY = Security(
    APIKeyHeader(
        name="X-API-Key",
        scheme_name="ApiKey",
        description="API key carrying a rate plan",
        auto_error=False,
    )
)
_ADMIN_KEY = Security(
    APIKeyHeader(
        name="X-Admin-Key",
        scheme_name="AdminKey",
        description="Operator key",
        auto_error=False,
    )
)
_ADMIN_ERRORS = {
    401: "Admin key missing or wrong",
    429: "Too many failed admin attempts, or the route's rate limit was reached",
    503: "Admin authorization or its storage is unavailable",
}
_SESSION_OWNER_ERRORS = {
    401: "Session token required",
    403: "Session token does not match this session",
    404: "Session not found or expired",
    409: "Another request for this session is still being processed",
    503: "Session storage is temporarily unavailable",
}

# Add rate limit handler
app.state.limiter = limiter
app.state.credential_issuance_guard = _credential_issuance_dependencies_healthy


def _rate_window_reset_seconds(request: Request) -> int:
    """Seconds until the exceeded rate-limit window reopens, at least one."""
    limit, identifiers = request.state.view_rate_limit
    try:
        window = request.app.state.limiter.limiter.get_window_stats(limit, *identifiers)
        remaining = window[0] - time.time()
    except Exception:
        # The breach is already established; a full window is a safe answer.
        logger.warning("rate_limit_window_unavailable")
        remaining = limit.get_expiry()
    return max(1, math.ceil(remaining))


async def _typed_rate_limit_handler(
    request: Request, exc: RateLimitExceeded
) -> JSONResponse:
    """Preserve SlowAPI's detail; add the stable category and a retry hint."""
    detail = f"Rate limit exceeded ({exc.detail}); wait before retrying"
    response = JSONResponse(
        status_code=429,
        content={
            "detail": detail,
            "error": detail,
            "code": error_code_for_status(429),
        },
        headers={"Retry-After": str(_rate_window_reset_seconds(request))},
    )
    return request.app.state.limiter._inject_headers(  # type: ignore[no-any-return]
        response, request.state.view_rate_limit
    )


app.add_exception_handler(RateLimitExceeded, cast(Any, _typed_rate_limit_handler))


async def _http_exception_handler(
    request: Request, exc: StarletteHTTPException
) -> Response:
    """Preserve `detail` compatibility and add one stable error category."""
    if (
        exc.status_code == 404
        and request.method in {"GET", "HEAD"}
        and not request.url.path.startswith("/api/")
        and "text/html" in request.headers.get("accept", "").lower()
    ):
        not_found_page = _static_dir / "404.html"
        if not_found_page.is_file():
            return FileResponse(str(not_found_page), status_code=404)
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": jsonable_encoder(exc.detail),
            "code": error_code_for_status(exc.status_code),
        },
        headers=exc.headers,
    )


async def _validation_exception_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return bounded validation details without reflecting rejected input."""
    public_errors: list[dict[str, Any]] = []
    for error in exc.errors()[:32]:
        public_location: list[str | int] = []
        for item in error.get("loc", ())[:16]:
            public_location.append(item if isinstance(item, int) else str(item)[:128])
        public_errors.append(
            {
                "type": str(error.get("type", "validation_error"))[:128],
                "loc": public_location,
                "msg": str(error.get("msg", "Invalid value"))[:512],
            }
        )
    return JSONResponse(
        status_code=422,
        content={
            "detail": public_errors,
            "code": error_code_for_status(422),
        },
    )


app.add_exception_handler(StarletteHTTPException, cast(Any, _http_exception_handler))
app.add_exception_handler(
    RequestValidationError, cast(Any, _validation_exception_handler)
)


async def _redis_unavailable_handler(
    _request: Request, _exc: RedisError
) -> JSONResponse:
    """Fail closed and promptly when the v2 session store is unavailable."""
    logger.warning("redis_request_unavailable")
    return JSONResponse(
        status_code=503,
        content={
            "detail": "METTLE session storage temporarily unavailable",
            "code": error_code_for_status(503),
        },
    )


app.add_exception_handler(RedisError, cast(Any, _redis_unavailable_handler))

# Add middlewares, innermost first
app.add_middleware(UnexpectedErrorMiddleware)
app.add_middleware(RequestBodyLimitMiddleware)
app.add_middleware(RetentionAuthorityMiddleware)
app.add_middleware(StaticGZipMiddleware)
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(CachePolicyMiddleware)
app.add_middleware(RequestIDMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=settings.allowed_origins != "*",
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
    expose_headers=["Retry-After", "X-Request-ID", "X-METTLE-Source-Revision"],
)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.trusted_hosts_list)
app.add_middleware(CloudflareClientIPMiddleware)


# === Request/Response Models ===
class StartSessionRequest(BaseModel):
    """Request to start a METTLE quick screening session."""

    difficulty: Difficulty = Field(
        default=Difficulty.BASIC,
        description="Screening difficulty level",
        json_schema_extra={"example": "basic"},
    )
    entity_id: str | None = Field(
        default=None,
        max_length=128,
        pattern=_STORABLE_TEXT,
        description="Optional self-asserted label, copied unverified into the result and any badge",
        json_schema_extra={"example": "my-agent-001"},
    )

    @field_validator("entity_id")
    @classmethod
    def validate_entity_id(_cls, v: str | None) -> str | None:
        """Sanitize entity_id."""
        if v is not None:
            # Strip whitespace and limit characters
            v = v.strip()[:128]
        return v


class StartSessionResponse(BaseModel):
    """Response with session info and first challenge."""

    session_id: str = Field(description="Unique session identifier")
    session_token: str = Field(
        description="Bearer token required for answering and reading this session"
    )
    difficulty: Difficulty = Field(description="Selected difficulty level")
    total_challenges: int = Field(description="Total number of challenges to complete")
    current_challenge: Challenge = Field(description="First challenge to answer")
    message: str = Field(description="Status message")

    model_config = {
        "json_schema_extra": {
            "example": {
                "session_id": "ses_0123456789abcdef01234567",
                "session_token": "<keep secret; send as X-Session-Token>",  # nosec B105
                "difficulty": "basic",
                "total_challenges": 3,
                "current_challenge": {
                    "id": "mtl_89abcdef0123456789abcdef",
                    "type": "speed_math",
                    "prompt": "Calculate: 4817 + 290356",
                    "data": {},
                    "issued_at": "2026-12-24T12:00:00Z",
                    "expires_at": "2026-12-24T12:00:02.500000Z",
                    "time_limit_ms": 2500,
                },
                "message": "METTLE screening started. 3 challenges to complete.",
            }
        }
    }


class SubmitAnswerRequest(BaseModel):
    """Submit an answer to a challenge."""

    session_id: str = Field(
        description="Session identifier from start response",
        min_length=1,
        max_length=64,
        pattern=r"^ses_[a-f0-9]{24}$",
    )
    challenge_id: str = Field(
        description="Challenge identifier to answer",
        min_length=1,
        max_length=64,
        pattern=r"^mtl_[a-f0-9]{24}$",
    )
    answer: str = Field(
        description="Your answer to the challenge",
        max_length=1024,
    )

    @field_validator("answer")
    @classmethod
    def validate_answer(_cls, v: str) -> str:
        """Sanitize and validate answer."""
        if len(v) > 1024:
            raise ValueError("Answer exceeds maximum length of 1024 characters")
        return v


class SubmitAnswerResponse(BaseModel):
    """Response after submitting an answer."""

    result: VerificationResult = Field(description="Result of this challenge")
    next_challenge: Challenge | None = Field(
        description="Next challenge, or null if complete"
    )
    session_complete: bool = Field(description="Whether session is complete")
    challenges_remaining: int = Field(description="Number of challenges left")


def _attach_stable_session_badge(
    session: MettleSession,
    result: MettleResult,
) -> None:
    """Attach one stable server-issued badge to a passing session.

    The badge records that this reverse-CAPTCHA session passed. The optional
    ``entity_id`` remains explicitly self-asserted and is never represented as
    a proven identity on the public legacy API.
    """
    result.assurance = "mettle_behavioral_verification"
    if not result.verified:
        result.credential_eligible = False
        result.tier = "none"
        result.badge = None
        result.badge_info = None
        return
    if not settings.credential_issuance_enabled:
        result.credential_eligible = False
        result.tier = "silver" if session.difficulty == Difficulty.FULL else "bronze"
        result.badge = None
        result.badge_info = None
        return
    if not settings.secret_key:
        # Production configuration requires a signing key. Development without
        # one may still return the pass result, but must never emit an unsigned
        # or forgeable badge.
        result.credential_eligible = False
        result.tier = "silver" if session.difficulty == Difficulty.FULL else "bronze"
        result.badge = None
        result.badge_info = None
        return
    if session.badge_info is None:
        if db:
            try:
                stored_session = db.get_session(
                    session.session_id,
                    raise_on_error=True,
                )
            except RuntimeError as exc:
                operational_metrics.observe_dependency_error("database")
                raise HTTPException(
                    status_code=503,
                    detail="Session storage is temporarily unavailable; try again shortly",
                ) from exc
            if stored_session is None:
                raise HTTPException(
                    status_code=503,
                    detail="Session storage is temporarily unavailable; try again shortly",
                )
            stored_badge = stored_session.get("badge_info")
            if stored_badge is not None:
                try:
                    session.badge_info = BadgeInfo.model_validate(stored_badge)
                except (TypeError, ValueError) as exc:
                    raise HTTPException(
                        status_code=503,
                        detail="Session storage is temporarily unavailable; try again shortly",
                    ) from exc
        if session.badge_info is not None:
            result.credential_eligible = True
            result.tier = (
                "silver" if session.difficulty == Difficulty.FULL else "bronze"
            )
            result.badge_info = session.badge_info
            result.badge = session.badge_info.token
            return
        badge_data = generate_signed_badge(
            entity_id=session.entity_id,
            difficulty=session.difficulty.value,
            pass_rate=result.pass_rate,
            session_id=session.session_id,
        )
        session.badge_info = BadgeInfo(
            token=badge_data["token"],
            expires_at=datetime.fromisoformat(badge_data["expires_at"]),
            freshness_nonce=badge_data["freshness_nonce"],
            signed=True,
            jti=badge_data["jti"],
            credential_schema_version=badge_data["credential_schema_version"],
            suite_policy_version=badge_data["suite_policy_version"],
        )
    result.credential_eligible = True
    result.tier = "silver" if session.difficulty == Difficulty.FULL else "bronze"
    result.badge_info = session.badge_info
    result.badge = session.badge_info.token


def _require_session_access(request: Request, session: MettleSession) -> None:
    """Authorize a legacy-session operation using its independent bearer token."""
    presented = request.headers.get("X-Session-Token")
    if not presented:
        raise HTTPException(status_code=401, detail="Session token required")
    presented_hash = hashlib.sha256(presented.encode()).hexdigest()
    if not hmac.compare_digest(presented_hash, session.access_token_hash):
        raise HTTPException(
            status_code=403, detail="Session token does not match this session"
        )


async def _preauthorize_legacy_session(
    store: LegacySessionStore,
    request: Request,
    session_id: str,
) -> None:
    """Authenticate a Redis session before allocating its mutation lock."""
    record = await store.load(session_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Session not found or expired")
    _require_session_access(request, record.session)


def _arm_recovered_challenge(session: MettleSession) -> None:
    """Start a recovered challenge's clock on the owner's first access."""
    current_index = len(session.results)
    if session.completed or current_index >= len(session.challenges):
        return
    _open_session(session)
    challenge_id = session.challenges[current_index].id
    challenge_data = challenges.get(challenge_id)
    if challenge_data is not None and challenge_data[1] is None:
        challenges[challenge_id] = (challenge_data[0], time.time())


class BadgeVerifyResponse(BaseModel):
    """Response for badge verification."""

    valid: bool = Field(description="Whether the badge is valid")
    payload: dict[str, Any] | None = Field(
        default=None,
        description="Badge payload if valid",
    )
    error: str | None = Field(default=None, description="Error message if invalid")
    expires_at: str | None = Field(
        default=None, description="When the badge expires (ISO format)"
    )
    revoked: bool = Field(
        default=False, description="Whether the badge has been revoked"
    )


class BadgeVerifyRequest(BaseModel):
    """Request body for badge verification without URL token exposure."""

    token: str = Field(
        ...,
        min_length=1,
        max_length=8192,
        description="The signed METTLE badge token to verify",
    )


# === API Endpoints (mounted at /api) ===
@api_router.get(
    "/",
    tags=["Status"],
    summary="API Information",
    description="Get basic API information and available endpoints.",
)
async def api_root():
    """METTLE API root."""
    return {
        "name": "METTLE",
        "full_name": "Machine Evaluation Through Turing-inverse Logic Examination",
        "tagline": "Measure your mettle.",
        "description": "An experimental reverse CAPTCHA: timed challenges that measure performance during one session. A result does not establish identity, non-human substrate, or trustworthiness; never use it alone to admit a counterparty.",
        "version": settings.api_version,
        "documentation": "/guide",
        "endpoints": {
            "POST /api/session/start": "Start a quick screening session",
            "POST /api/session/answer": "Submit an answer to the current challenge",
            "GET /api/session/{session_id}": "Get session status",
            "GET /api/session/{session_id}/result": "Get the final screening result",
            "POST /api/badge/verify": "Verify a quick-API badge",
            "GET /api/health": "Health check",
            "GET /api/mettle/suites": "List the suites (authenticated API; API key required)",
            "POST /api/mettle/sessions": "Start an authenticated suite session (API key required)",
            "GET /api/mettle/.well-known/vcp-keys": "Get credential issuer public keys",
        },
    }


@api_router.get(
    "/health",
    tags=["Status"],
    summary="Health Check",
    description="Check API health and get operational statistics.",
)
async def health():
    """Return the coarse public health signal used by uptime monitors."""
    return {
        "status": "healthy",
        "version": settings.api_version,
        "source_revision": deployed_source_revision(),
    }


@api_router.get("/health/live", include_in_schema=False)
async def liveness() -> dict[str, str]:
    """Report process liveness without consulting external dependencies."""
    return {"status": "alive", "source_revision": deployed_source_revision()}


@api_router.get("/health/ready", include_in_schema=False)
async def readiness(request: Request) -> JSONResponse:
    """Fail until every production authority is reachable."""
    source_revision = deployed_source_revision()
    source_identity_ready = source_revision != "unknown" or not settings.is_production
    database_ready = not settings.use_database
    database_schema_ready = not settings.use_database
    if settings.use_database and db is not None:
        database_ready = await asyncio.to_thread(db.check_health)
        database_schema_ready = await asyncio.to_thread(db.check_schema_current)

    redis_ready = not bool(settings.redis_url)
    redis_client = getattr(request.app.state, "redis", None)
    if settings.redis_url and redis_client is not None:
        try:
            redis_ready = bool(await redis_client.ping())
        except Exception as exc:
            logger.warning("redis_readiness_failed", error=type(exc).__name__)
            redis_ready = False

    ready = (
        source_identity_ready
        and database_ready
        and database_schema_ready
        and redis_ready
        and private_data_retention_healthy
    )
    return JSONResponse(
        status_code=200 if ready else 503,
        content={
            "status": "ready" if ready else "unavailable",
            "source_revision": source_revision,
        },
        headers={"Cache-Control": "no-store"},
    )


@api_router.get("/metrics", include_in_schema=False)
async def metrics(request: Request) -> Response:
    """Expose operational metrics only to the configured administrator."""
    await _require_admin(request)
    return Response(
        operational_metrics.render_openmetrics(),
        media_type="text/plain; version=0.0.4",
        headers={"Cache-Control": "no-store"},
    )


@api_router.post(
    "/session/start",
    response_model=StartSessionResponse,
    tags=["Session"],
    summary="Start Screening Session",
    description="Begin a new METTLE quick screening session. Returns the first challenge, whose clock starts now. No API key is needed; sending one charges the session to that key's daily allowance.",
    responses={
        200: {"description": "Session started successfully"},
        **error_responses(
            {
                401: "The supplied API key is not valid",
                429: "Per-minute or daily session limit reached",
                503: "Session storage or API key verification is temporarily unavailable",
            }
        ),
    },
    openapi_extra={"security": [{}, {"ApiKey": []}]},
)
@limiter.limit(settings.rate_limit_sessions)
async def start_session(
    request: Request,
    body: StartSessionRequest = Body(
        ...,
        openapi_examples={
            "basic": {
                "summary": "Basic Screening",
                "description": "Three challenges with 2–3 s limits",
                "value": {"difficulty": "basic", "entity_id": "my-agent-001"},
            },
            "full": {
                "summary": "Full Screening",
                "description": "Five challenges with 0.4–1 s limits",
                "value": {"difficulty": "full", "entity_id": "advanced-agent"},
            },
            "anonymous": {
                "summary": "Anonymous",
                "description": "Screen without an entity ID",
                "value": {"difficulty": "basic"},
            },
        },
    ),
):
    """Start a new METTLE quick screening session."""
    await _reserve_public_session_quota(request)
    session_id = f"ses_{secrets.token_hex(12)}"
    session_token = secrets.token_urlsafe(32)

    # Check for collusion patterns off the event loop so sync DB queries never
    # stall concurrent challenge timers.
    ip_address = get_remote_address(request)
    collusion_check = await asyncio.to_thread(
        CollusionDetector.check_collusion, body.entity_id or "", ip_address
    )

    # Log if collusion detected (but don't block - allow verification to proceed)
    if collusion_check.get("flagged"):
        logger.warning(
            "collusion_flagged",
            entity_id=body.entity_id,
            ip_address=ip_address[:15] if ip_address else None,
            risk_score=collusion_check.get("risk_score"),
            warnings=collusion_check.get("warnings"),
        )

    # Generate challenges
    challenge_list = generate_challenge_set(body.difficulty)

    # Create session
    session = MettleSession(
        session_id=session_id,
        entity_id=body.entity_id,
        difficulty=body.difficulty,
        challenges=challenge_list,
        access_token_hash=hashlib.sha256(session_token.encode()).hexdigest(),
    )

    first_challenge = challenge_list[0]
    await _create_legacy_session_state(request, session, time.time())

    # Log session start
    logger.info(
        "session_started",
        session_id=session_id,
        difficulty=body.difficulty.value,
        challenges_count=len(challenge_list),
    )

    return StartSessionResponse(
        session_id=session_id,
        session_token=session_token,
        difficulty=body.difficulty,
        total_challenges=len(challenge_list),
        current_challenge=first_challenge.sanitized(),  # Never expose answers
        message=f"METTLE screening started. {len(challenge_list)} challenges to complete.",
    )


class BatchStartRequest(BaseModel):
    """Request to start multiple screening sessions."""

    entity_ids: list[
        Annotated[str, Field(min_length=1, max_length=128, pattern=_STORABLE_TEXT)]
    ] = Field(
        ...,
        min_length=1,
        max_length=50,
        description="Self-asserted entity labels, one session each (max 50); copied unverified into each result",
    )
    difficulty: Difficulty = Field(
        default=Difficulty.BASIC,
        description="Screening difficulty for all sessions",
    )

    @field_validator("entity_ids")
    @classmethod
    def validate_entity_ids(_cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        for raw in values:
            item = raw.strip()
            if not item:
                raise ValueError("entity_ids cannot contain blank values")
            if len(item) > 128:
                raise ValueError("entity_id exceeds maximum length of 128 characters")
            cleaned.append(item)
        return cleaned


class BatchSession(BaseModel):
    """One entry of a batch start: a session, or the reason there is none."""

    entity_id: str = Field(description="The label this entry was requested for")
    session_id: str | None = None
    session_token: str | None = Field(
        default=None,
        description="Bearer token for this session, sent as X-Session-Token",
    )
    challenge_id: str | None = Field(
        default=None, description="ID of the first challenge, not yet issued"
    )
    total_challenges: int | None = None
    error: str | None = Field(
        default=None, description="Present only when the session could not be started"
    )


class BatchStartResponse(BaseModel):
    """Response with multiple session starts."""

    sessions: list[BatchSession] = Field(
        description="One entry per entity label, in request order"
    )
    total: int = Field(description="Total sessions started")
    failed: int = Field(description="Number of failed starts")


@api_router.post(
    "/session/batch",
    response_model=BatchStartResponse,
    tags=["Session"],
    summary="Batch Start Sessions",
    response_model_exclude_none=True,
    dependencies=[_API_KEY],
    description="Create up to 50 screening sessions at once (Pro or Enterprise plan). No clock is running yet: `GET /api/session/{session_id}` with that session's token returns its first challenge and starts the clock.",
    responses={
        200: {"description": "Sessions created"},
        **error_responses(
            {
                401: "API key missing or invalid",
                403: "Batch sessions require a Pro or Enterprise plan API key",
                429: "Per-minute or daily session limit reached",
                503: "Session storage or API key verification is temporarily unavailable",
            }
        ),
    },
)
@limiter.limit("5/minute")
async def batch_start_sessions(request: Request, body: BatchStartRequest):
    """Create multiple screening sessions in one request.

    Every clock starts when that session is first read, together with the
    disclosure of its first prompt. Starting them here would charge each
    respondent for the time spent creating the others.

    SECURITY: Batch start lets a single request spin up many sessions, so it is
    gated behind an API key whose tier includes the ``batch`` feature. Anonymous
    or free-tier callers cannot use it (DoS / abuse protection).
    """
    # Require a valid API key with the "batch" feature (pro/enterprise tier)
    api_key = request.headers.get("X-API-Key")
    if not api_key:
        raise HTTPException(status_code=401, detail="API key required")

    try:
        key_data = await asyncio.to_thread(RateTier.get_key_data, api_key)
    except RuntimeError as exc:
        operational_metrics.observe_dependency_error("database")
        raise HTTPException(
            status_code=503,
            detail="API key verification is temporarily unavailable; try again shortly",
        ) from exc
    if key_data is None:
        raise HTTPException(status_code=401, detail="Invalid API key")

    tier = key_data.get("tier", "free")
    features = RateTier.get_limits(tier).get("features", [])
    if "batch" not in features and "all" not in features:
        raise HTTPException(
            status_code=403,
            detail="Batch sessions require a Pro or Enterprise plan API key",
        )

    # Enforce per-key daily session limits
    try:
        allowed, message = await asyncio.to_thread(
            RateTier.check_limit,
            api_key,
            "session",
            len(body.entity_ids),
            key_data=key_data,
        )
    except RuntimeError as exc:
        operational_metrics.observe_dependency_error("database")
        raise HTTPException(
            status_code=503,
            detail="API key usage persistence unavailable",
        ) from exc
    if not allowed:
        raise _session_quota_error(message)

    results = []
    failed = 0

    for entity_id in body.entity_ids:
        try:
            session_id = f"ses_{secrets.token_hex(12)}"
            session_token = secrets.token_urlsafe(32)
            challenge_list = generate_challenge_set(body.difficulty)

            session = MettleSession(
                session_id=session_id,
                entity_id=entity_id,
                difficulty=body.difficulty,
                challenges=challenge_list,
                opened=False,
                access_token_hash=hashlib.sha256(session_token.encode()).hexdigest(),
            )
            await _create_legacy_session_state(request, session, None)

            results.append(
                BatchSession(
                    entity_id=entity_id,
                    session_id=session_id,
                    session_token=session_token,
                    challenge_id=challenge_list[0].id,
                    total_challenges=len(challenge_list),
                )
            )
        except Exception as exc:
            logger.warning(
                "batch_start_failed",
                entity_id=entity_id,
                error=type(exc).__name__,
            )
            failed += 1
            results.append(
                BatchSession(entity_id=entity_id, error="Session could not be started")
            )

    logger.info(
        "batch_sessions_started",
        total=len(body.entity_ids),
        success=len(body.entity_ids) - failed,
        failed=failed,
    )

    return BatchStartResponse(
        sessions=results,
        total=len(body.entity_ids),
        failed=failed,
    )


@api_router.post(
    "/session/answer",
    response_model=SubmitAnswerResponse,
    tags=["Session"],
    summary="Submit Answer",
    description="Submit an answer to the current challenge.",
    dependencies=[_SESSION_TOKEN],
    responses={
        200: {"description": "Answer processed"},
        **error_responses(
            _SESSION_OWNER_ERRORS
            | {
                404: "Session not found, expired, or already completed; "
                "or challenge not found: already answered or no longer current",
                429: "Per-minute answer limit reached",
            }
        ),
    },
)
@limiter.limit(settings.rate_limit_answers)
async def submit_answer(request: Request, body: SubmitAnswerRequest):
    """Submit an answer to the current challenge."""
    store = _legacy_session_store(request)
    transition: _LegacyAnswerTransition

    if store is not None:
        try:
            await _preauthorize_legacy_session(store, request, body.session_id)
            async with store.mutation(body.session_id):
                record = await store.load(body.session_id)
                if record is None or record.session.completed:
                    logger.warning("session_invalid", session_id=body.session_id)
                    raise HTTPException(
                        status_code=404,
                        detail="Session not found, expired, or already completed",
                    )
                previous_record = LegacySessionRecord(
                    session=record.session.model_copy(deep=True),
                    issued_at=record.issued_at,
                )
                session = record.session
                _require_session_access(request, session)
                transition = _apply_legacy_answer(
                    session,
                    body,
                    record.issued_at,
                )
                if transition.final_result is not None:
                    await asyncio.to_thread(
                        _attach_stable_session_badge, session, transition.final_result
                    )
                credential_added = (
                    session.badge_info is not transition.previous_badge_info
                )
                if credential_added and not await asyncio.to_thread(
                    _persist_legacy_progress, session
                ):
                    _log_legacy_persistence_failure(session.session_id)
                    raise HTTPException(
                        status_code=503,
                        detail="Session storage is temporarily unavailable; try again shortly",
                    )
                await store.save(
                    LegacySessionRecord(
                        session=session,
                        issued_at=transition.next_issued_at,
                    )
                )
                if not credential_added and not await asyncio.to_thread(
                    _persist_legacy_progress, session
                ):
                    await store.save(previous_record)
                    _log_legacy_persistence_failure(session.session_id)
                    raise HTTPException(
                        status_code=503,
                        detail="Session storage is temporarily unavailable; try again shortly",
                    )
        except LegacySessionBusyError as exc:
            raise HTTPException(
                status_code=409,
                detail="Another request for this session is still being processed",
            ) from exc
        except (RedisError, LegacySessionStateError) as exc:
            operational_metrics.observe_dependency_error("redis")
            logger.warning(
                "legacy_session_update_failed",
                session_id=body.session_id,
                error=type(exc).__name__,
            )
            raise HTTPException(
                status_code=503,
                detail="Session storage is temporarily unavailable; try again shortly",
            ) from exc
    else:
        memory_session = sessions.get(body.session_id)
        if not memory_session or memory_session.completed:
            logger.warning("session_invalid", session_id=body.session_id)
            raise HTTPException(
                status_code=404,
                detail="Session not found, expired, or already completed",
            )
        session = memory_session
        _require_session_access(request, session)
        _arm_recovered_challenge(session)

        current_index = len(session.results)
        if (
            current_index >= len(session.challenges)
            or session.challenges[current_index].id != body.challenge_id
        ):
            logger.warning(
                "challenge_session_mismatch",
                session_id=body.session_id,
                challenge_id=body.challenge_id,
            )
            raise HTTPException(
                status_code=404,
                detail="Challenge not found: already answered or no longer current",
            )

        challenge_data = challenges.pop(body.challenge_id, None)
        if not challenge_data:
            logger.warning(
                "challenge_not_found",
                session_id=body.session_id,
                challenge_id=body.challenge_id,
            )
            raise HTTPException(
                status_code=404,
                detail="Challenge not found: already answered or no longer current",
            )

        challenge, issued_at = challenge_data
        transition = _apply_legacy_answer(session, body, issued_at)
        if transition.final_result is not None:
            # No await here: without Redis there is no lock, and a concurrent
            # read must never see a completed session that is still unbadged.
            _attach_stable_session_badge(session, transition.final_result)
        if transition.next_challenge is not None:
            challenges[transition.next_challenge.id] = (
                transition.next_challenge,
                transition.next_issued_at,
            )

        # Nor here: another answer accepted during this write would be the one
        # that the rollback below removed.
        if not _persist_legacy_progress(session):
            session.results.pop()
            session.completed = False
            session.completed_at = None
            session.badge_info = transition.previous_badge_info
            if transition.next_challenge is not None:
                challenges.pop(transition.next_challenge.id, None)
            challenges[challenge.id] = (challenge, transition.issued_at)
            raise HTTPException(
                status_code=503,
                detail="Session storage is temporarily unavailable; try again shortly",
            )

    logger.info(
        "challenge_answered",
        session_id=body.session_id,
        challenge_id=body.challenge_id,
        challenge_type=transition.challenge.type.value,
        passed=transition.result.passed,
        response_time_ms=transition.result.response_time_ms,
    )

    if transition.final_result is not None:
        # Record for collusion detection only after durable session state exists.
        ip_address = get_remote_address(request)
        await asyncio.to_thread(
            CollusionDetector.record_verification,
            entity_id=session.entity_id,
            ip_address=ip_address,
            passed=transition.final_result.verified,
        )

        logger.info(
            "session_completed",
            session_id=body.session_id,
            verified=transition.final_result.verified,
            pass_rate=transition.final_result.pass_rate,
        )

        # Public legacy sessions accept a self-asserted entity_id and therefore
        # have no authority to emit events for an entity-owned webhook.

    return SubmitAnswerResponse(
        result=transition.result,
        next_challenge=transition.next_challenge.sanitized()
        if transition.next_challenge
        else None,
        session_complete=transition.next_challenge is None,
        challenges_remaining=transition.challenges_remaining,
    )


@api_router.get(
    "/session/{session_id}",
    tags=["Session"],
    summary="Get Session Status",
    description="Get the current status of a quick screening session. While it is in progress, `current_challenge` repeats the outstanding prompt without resetting its clock, so a respondent whose last response was lost can carry on. For a session created in a batch, the first read issues the first challenge and starts its clock.",
    dependencies=[_SESSION_TOKEN],
    responses={
        200: {"description": "Session status returned"},
        **error_responses(_SESSION_OWNER_ERRORS),
    },
)
async def get_session(request: Request, session_id: str):
    """Get session status and results."""
    store = _legacy_session_store(request)
    if store is not None:
        try:
            await _preauthorize_legacy_session(store, request, session_id)
            async with store.mutation(session_id):
                record = await store.load(session_id)
                if record is None:
                    raise HTTPException(
                        status_code=404, detail="Session not found or expired"
                    )
                session = record.session
                _require_session_access(request, session)
                issued_at = record.issued_at
                changed = False
                if not session.completed and issued_at is None:
                    _open_session(session)
                    issued_at = time.time()
                    changed = True
                result = None
                previous_badge_info = session.badge_info
                if session.completed:
                    result = _session_result(session)
                    await asyncio.to_thread(
                        _attach_stable_session_badge, session, result
                    )
                    changed = session.badge_info is not previous_badge_info
                if changed:
                    if (
                        session.badge_info is not previous_badge_info
                        and not await asyncio.to_thread(
                            _persist_legacy_progress, session
                        )
                    ):
                        _log_legacy_persistence_failure(session_id)
                        raise HTTPException(
                            status_code=503,
                            detail="Session storage is temporarily unavailable; try again shortly",
                        )
                    await store.save(
                        LegacySessionRecord(session=session, issued_at=issued_at)
                    )
        except LegacySessionBusyError as exc:
            raise HTTPException(
                status_code=409,
                detail="Another request for this session is still being processed; try again in a moment",
            ) from exc
        except (RedisError, LegacySessionStateError) as exc:
            operational_metrics.observe_dependency_error("redis")
            raise HTTPException(
                status_code=503,
                detail="Session storage is temporarily unavailable; try again shortly",
            ) from exc
    else:
        memory_session = sessions.get(session_id)
        if not memory_session:
            raise HTTPException(status_code=404, detail="Session not found or expired")
        session = memory_session
        _require_session_access(request, session)
        _arm_recovered_challenge(session)
        result = None

    if session.completed:
        if result is None:
            result = _session_result(session)
            previous_badge_info = session.badge_info
            _attach_stable_session_badge(session, result)
            if (
                session.badge_info is not previous_badge_info
                and not _persist_legacy_progress(session)
            ):
                session.badge_info = previous_badge_info
                raise HTTPException(
                    status_code=503,
                    detail="Session storage is temporarily unavailable; try again shortly",
                )
        return {
            "session_id": session_id,
            "status": "completed",
            "result": result,
        }
    else:
        return {
            "session_id": session_id,
            "status": "in_progress",
            "completed_challenges": len(session.results),
            "total_challenges": len(session.challenges),
            "results_so_far": session.results,
            "current_challenge": session.challenges[len(session.results)].sanitized(),
        }


@api_router.get(
    "/session/{session_id}/result",
    response_model=MettleResult,
    tags=["Session"],
    summary="Get Final Result",
    description="Get the final screening result for a completed quick session.",
    dependencies=[_SESSION_TOKEN],
    responses={
        200: {"description": "Final result returned"},
        **error_responses({400: "Session not yet completed"} | _SESSION_OWNER_ERRORS),
    },
)
async def get_result(request: Request, session_id: str):
    """Get final METTLE result for a completed session."""
    store = _legacy_session_store(request)
    if store is not None:
        try:
            await _preauthorize_legacy_session(store, request, session_id)
            async with store.mutation(session_id):
                record = await store.load(session_id)
                if record is None:
                    raise HTTPException(
                        status_code=404, detail="Session not found or expired"
                    )
                session = record.session
                _require_session_access(request, session)
                if not session.completed:
                    raise HTTPException(
                        status_code=400,
                        detail="Session not yet completed; answer the remaining challenges first",
                    )
                result = _session_result(session)
                previous_badge_info = session.badge_info
                await asyncio.to_thread(_attach_stable_session_badge, session, result)
                if session.badge_info is not previous_badge_info:
                    if not await asyncio.to_thread(_persist_legacy_progress, session):
                        _log_legacy_persistence_failure(session_id)
                        raise HTTPException(
                            status_code=503,
                            detail="Session storage is temporarily unavailable; try again shortly",
                        )
                    await store.save(
                        LegacySessionRecord(
                            session=session,
                            issued_at=record.issued_at,
                        )
                    )
        except LegacySessionBusyError as exc:
            raise HTTPException(
                status_code=409,
                detail="Another request for this session is still being processed; try again in a moment",
            ) from exc
        except (RedisError, LegacySessionStateError) as exc:
            operational_metrics.observe_dependency_error("redis")
            raise HTTPException(
                status_code=503,
                detail="Session storage is temporarily unavailable; try again shortly",
            ) from exc
    else:
        memory_session = sessions.get(session_id)
        if not memory_session:
            raise HTTPException(status_code=404, detail="Session not found or expired")
        session = memory_session
        _require_session_access(request, session)
        if not session.completed:
            raise HTTPException(
                status_code=400,
                detail="Session not yet completed; answer the remaining challenges first",
            )
        result = _session_result(session)
        previous_badge_info = session.badge_info
        _attach_stable_session_badge(session, result)
        if (
            session.badge_info is not previous_badge_info
            and not _persist_legacy_progress(session)
        ):
            session.badge_info = previous_badge_info
            raise HTTPException(
                status_code=503,
                detail="Session storage is temporarily unavailable; try again shortly",
            )

    return result


# === Badge Issuance And Verification ===
def generate_signed_badge(
    entity_id: str | None,
    difficulty: str,
    pass_rate: float,
    session_id: str,
) -> dict[str, Any]:
    """Issue a signed, time-limited reverse-CAPTCHA pass credential."""
    if not settings.secret_key:
        raise ValueError("Cannot issue badge: METTLE_SECRET_KEY is not configured")

    now = datetime.now(timezone.utc)
    expires_at = now.timestamp() + settings.badge_expiry_seconds
    tier = "silver" if difficulty == Difficulty.FULL.value else "bronze"
    freshness_nonce = secrets.token_hex(16)
    jti = secrets.token_hex(16)
    payload = {
        "credential_type": "mettle-reverse-captcha-pass",
        "credential_schema_version": CREDENTIAL_SCHEMA_VERSION,
        "suite_policy_version": SUITE_POLICY_VERSION,
        "entity_id": entity_id,
        "entity_id_verified": False,
        "identity_binding": "self_asserted",
        "attests": "mettle_session_passed",
        "verified": True,
        "tier": tier,
        "difficulty": difficulty,
        "pass_rate": round(pass_rate, 4),
        "session_id": session_id,
        "iss": "mettle-api",
        "iat": now.timestamp(),
        "exp": expires_at,
        "jti": jti,
        "nonce": freshness_nonce,
        "version": settings.api_version,
    }
    token = jwt.encode(payload, settings.secret_key, algorithm="HS256")
    return {
        "token": token,
        "expires_at": datetime.fromtimestamp(expires_at, tz=timezone.utc).isoformat(),
        "freshness_nonce": freshness_nonce,
        "signed": True,
        "jti": jti,
        "tier": tier,
        "credential_schema_version": CREDENTIAL_SCHEMA_VERSION,
        "suite_policy_version": SUITE_POLICY_VERSION,
    }


def _verify_badge_token(token: str) -> BadgeVerifyResponse:
    """Verify a METTLE badge token against issuer policy and revocation state."""
    if not settings.secret_key:
        # SECURITY: Reject ALL badges when signing not configured
        # Never accept simple tokens - they can be trivially forged
        return BadgeVerifyResponse(
            valid=False,
            error="Badge verification not configured (no signing key)",
        )

    try:
        payload = jwt.decode(
            token,
            settings.secret_key,
            algorithms=["HS256"],
            issuer="mettle-api",
            leeway=CREDENTIAL_CLOCK_SKEW_SECONDS,
            options={"require": ["exp", "iat", "iss", "jti", "session_id"]},
        )

        # Revocation is process-local when persistence is disabled and durable
        # when the database layer is enabled. Database errors fail closed.
        jti = payload.get("jti")
        if jti:
            try:
                is_revoked = jti in revoked_badges or bool(
                    db and db.is_badge_revoked(jti, raise_on_error=True)
                )
            except RuntimeError:
                return BadgeVerifyResponse(
                    valid=False,
                    error="Badge revocation status is temporarily unavailable",
                )
            if is_revoked:
                return BadgeVerifyResponse(
                    valid=False,
                    error="Badge has been revoked",
                    revoked=True,
                )

        # A badge from an earlier policy, or from none, says nothing about this one.
        if not credential_versions_supported(payload):
            return BadgeVerifyResponse(
                valid=False,
                error="Badge was issued under an unsupported schema or suite policy",
            )

        # Extract expiry info
        exp = payload.get("exp")
        expires_at = None
        if exp:
            expires_at = datetime.fromtimestamp(exp, tz=timezone.utc).isoformat()

        return BadgeVerifyResponse(
            valid=True,
            payload=payload,
            expires_at=expires_at,
        )
    except jwt.ExpiredSignatureError:
        return BadgeVerifyResponse(valid=False, error="Badge has expired")
    except jwt.InvalidTokenError:
        return BadgeVerifyResponse(valid=False, error="Invalid badge token")


@api_router.post(
    "/badge/verify",
    response_model=BadgeVerifyResponse,
    tags=["Badge"],
    summary="Verify Badge",
    description=(
        "Check a quick-API badge with this issuer, without placing the token in "
        "the request URL. A valid badge means a quick session passed and the "
        "badge is unexpired and unrevoked. The badge is a bearer token: it does "
        "not show that the presenter took the session. Never use it alone to "
        "admit a counterparty or grant privileges."
    ),
    responses={
        200: {"description": "Badge verification result"},
        **error_responses(
            {
                429: "Per-minute verification limit reached",
                503: "Paused while deletion of expired data cannot be confirmed",
            }
        ),
    },
)
@limiter.limit("100/minute")
async def verify_badge(request: Request, body: BadgeVerifyRequest):
    """Verify a METTLE badge supplied in the request body."""
    return await asyncio.to_thread(_verify_badge_token, body.token)


# === Revocation Endpoints ===


class RevokeBadgeRequest(BaseModel):
    """Request to revoke a legacy badge or Presence credential."""

    token: str | None = Field(
        None, max_length=8192, description="The legacy badge token to revoke"
    )
    jti: str | None = Field(
        None,
        pattern=r"^[0-9a-f]{32}$",
        description="The Presence credential JTI to revoke",
    )
    entity_id: str | None = Field(
        None,
        max_length=128,
        pattern=_STORABLE_TEXT,
        description="Optional entity claim recorded with a JTI revocation",
    )
    reason: str = Field(
        ...,
        min_length=10,
        max_length=500,
        pattern=_STORABLE_TEXT,
        description="Reason for revocation",
    )
    evidence: dict[str, Any] | None = Field(
        None, description="Optional evidence supporting revocation"
    )

    @field_validator("evidence")
    @classmethod
    def evidence_can_be_sent_again(
        cls, value: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        """Refuse NaN, infinity and broken text, which the audit list could not return."""
        try:
            json.dumps(value, allow_nan=False, ensure_ascii=False).encode()
        except ValueError:
            raise ValueError("evidence must be standard JSON") from None
        return value


class RevokeBadgeResponse(BaseModel):
    """Response after revoking a badge."""

    revoked: bool = Field(description="Whether the badge was revoked")
    jti: str | None = Field(None, description="The badge ID that was revoked")
    message: str = Field(description="Status message")


@api_router.post(
    "/badge/revoke",
    response_model=RevokeBadgeResponse,
    tags=["Badge"],
    summary="Revoke Badge",
    description="Revoke a quick-API badge by token, or a VCP credential by JTI (admin key required). Revoked items fail verification.",
    dependencies=[_ADMIN_KEY],
    responses={
        200: {
            "description": "Badge revoked, or already revoked earlier (`revoked: false`)"
        },
        **error_responses(
            {400: "Invalid token, or not exactly one of `token` and `jti`"}
            | _ADMIN_ERRORS
        ),
    },
)
@limiter.limit("10/minute")
async def revoke_badge(request: Request, body: RevokeBadgeRequest):
    """Revoke a METTLE badge.

    Once revoked, the badge will fail all future verification attempts.
    Revocations are logged with an audit trail.

    Requires admin API key for authorization.
    """
    await _require_admin(
        request,
        unauthorized_detail="Admin authorization required for badge revocation",
    )

    if bool(body.token) == bool(body.jti):
        raise HTTPException(
            status_code=400,
            detail="Supply exactly one legacy badge token or Presence credential JTI",
        )

    if body.jti:
        payload = {"jti": body.jti, "entity_id": body.entity_id}
    else:
        if not settings.secret_key:
            raise HTTPException(status_code=400, detail="Badge signing not configured")
        token = body.token
        if token is None:
            raise HTTPException(status_code=400, detail="Badge token is required")
        try:
            # Decode without verification to get JTI even if expired
            payload = jwt.decode(
                token,
                settings.secret_key,
                algorithms=["HS256"],
                issuer="mettle-api",
                options={
                    "verify_exp": False,
                    "require": ["iat", "iss", "session_id"],
                },
            )
        except jwt.InvalidTokenError:
            raise HTTPException(status_code=400, detail="Invalid badge token")

    jti = payload.get("jti")
    if not jti:
        raise HTTPException(status_code=400, detail="Badge has no revocable ID (jti)")

    try:
        already_revoked = jti in revoked_badges or bool(
            db
            and await asyncio.to_thread(db.is_badge_revoked, jti, raise_on_error=True)
        )
    except RuntimeError as e:
        raise HTTPException(
            status_code=503, detail="Revocation service temporarily unavailable"
        ) from e

    if already_revoked:
        return RevokeBadgeResponse(
            revoked=False,
            jti=jti,
            message="Badge already revoked",
        )

    if db and not await asyncio.to_thread(
        db.add_revoked_badge,
        jti,
        payload.get("entity_id"),
        body.reason,
        body.evidence,
    ):
        # Two requests can both pass the check above. The one that loses the
        # insert still finds the credential revoked, which is what it asked for.
        try:
            stored = await asyncio.to_thread(
                db.is_badge_revoked, jti, raise_on_error=True
            )
        except RuntimeError:
            stored = False
        if stored:
            return RevokeBadgeResponse(
                revoked=False,
                jti=jti,
                message="Badge already revoked",
            )
        raise HTTPException(
            status_code=503, detail="Failed to persist badge revocation"
        )

    # Add to revocation dict with memory limit after durable storage succeeds.
    add_with_limit(revoked_badges, jti, time.time(), MAX_REVOKED_BADGES)

    iat = payload.get("iat")
    badge_issued_at = (
        datetime.fromtimestamp(iat, tz=timezone.utc).isoformat()
        if isinstance(iat, (int, float))
        else payload.get("verified_at")
    )

    # Create audit record (bounded deque)
    audit_record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "jti": jti,
        "entity_id": payload.get("entity_id"),
        "reason": body.reason,
        "evidence": body.evidence,
        "badge_issued_at": badge_issued_at,
        "badge_difficulty": payload.get("difficulty"),
    }
    revocation_audit.append(audit_record)

    logger.info(
        "badge_revoked",
        jti=jti,
        entity_id=payload.get("entity_id"),
        reason=body.reason,
    )

    return RevokeBadgeResponse(
        revoked=True,
        jti=jti,
        message=f"Badge {jti[:8]}... has been revoked",
    )


@api_router.get(
    "/badge/revocations",
    tags=["Badge"],
    summary="List Revocations",
    description="List all badge revocations (audit trail). Requires admin key.",
    dependencies=[_ADMIN_KEY],
    responses=error_responses(_ADMIN_ERRORS),
)
async def list_revocations(request: Request):
    """Get the audit trail of badge revocations. Requires admin authorization."""
    await _require_admin(request)

    if db:
        try:
            revoked_count, audit_rows = await asyncio.gather(
                asyncio.to_thread(db.count_revoked_badges, raise_on_error=True),
                asyncio.to_thread(db.get_revoked_badges, 100, raise_on_error=True),
            )
            return {
                "revoked_count": revoked_count,
                "audit": audit_rows,
            }
        except RuntimeError as exc:
            raise HTTPException(
                status_code=503,
                detail="Revocation audit is temporarily unavailable",
            ) from exc

    return {
        "revoked_count": len(revoked_badges),
        "audit": list(revocation_audit)[-100:],  # Last 100 revocations
    }


# === Model Fingerprinting ===


class FingerprintSignature(TypedDict):
    patterns: list[str]
    avg_response_length: tuple[int, int]
    formatting_style: str


class ModelFingerprinter:
    """Score text against stock phrases loosely associated with model families.

    Experimental heuristic: it cannot identify a model, vendor, or substrate.
    """

    # Known model family signatures
    SIGNATURES: dict[str, FingerprintSignature] = {
        "claude": {
            "patterns": ["I'd be happy to", "I cannot", "I should note"],
            "avg_response_length": (50, 200),
            "formatting_style": "structured",
        },
        "gpt": {
            "patterns": ["Sure!", "Certainly!", "I can help"],
            "avg_response_length": (30, 150),
            "formatting_style": "conversational",
        },
        "gemini": {
            "patterns": ["Here's", "Let me", "I'll"],
            "avg_response_length": (40, 180),
            "formatting_style": "mixed",
        },
        "llama": {
            "patterns": ["<s>", "[INST]", "###"],
            "avg_response_length": (20, 100),
            "formatting_style": "raw",
        },
    }

    @staticmethod
    def fingerprint(responses: list[str]) -> dict[str, Any]:
        """Analyze responses and return model family confidence scores."""
        if not responses:
            return {"error": "No responses to analyze", "scores": {}}

        scores: dict[str, float] = {
            family: 0.0 for family in ModelFingerprinter.SIGNATURES
        }

        # Concatenate responses for analysis
        combined = " ".join(responses).lower()
        total_len = len(combined)

        for family, sig in ModelFingerprinter.SIGNATURES.items():
            # Check for characteristic patterns
            pattern_matches = sum(1 for p in sig["patterns"] if p.lower() in combined)
            scores[family] += pattern_matches * 0.15

            # Check response length distribution
            avg_len = total_len / len(responses) if responses else 0
            min_len, max_len = sig["avg_response_length"]
            if min_len <= avg_len <= max_len:
                scores[family] += 0.2

        # Normalize scores to sum to 1.0
        total = sum(scores.values())
        if total > 0:
            scores = {k: round(v / total, 3) for k, v in scores.items()}
        else:
            # Equal distribution if no signals
            scores = {k: round(1.0 / len(scores), 3) for k in scores}

        # Determine most likely family
        best_match = max(scores, key=lambda k: scores[k])
        confidence = scores[best_match]

        return {
            "scores": scores,
            "best_match": best_match,
            "confidence": confidence,
            "responses_analyzed": len(responses),
        }


# === Collusion Detection Endpoints ===


@api_router.get(
    "/security/collusion",
    tags=["Status"],
    summary="Collusion Detection Stats",
    description="Get collusion detection statistics and patterns. Requires admin key.",
    dependencies=[_ADMIN_KEY],
    responses=error_responses(_ADMIN_ERRORS),
)
async def get_collusion_stats(request: Request):
    """Get collusion detection statistics. Requires admin authorization.

    SECURITY: Thresholds are security-sensitive - exposing them helps attackers evade.
    """
    await _require_admin(request)

    return {
        "stats": CollusionDetector.get_stats(),
        "thresholds": {
            "clique_threshold": CollusionDetector.CLIQUE_THRESHOLD,
            "time_window_seconds": CollusionDetector.TIME_WINDOW_SECONDS,
            "sync_threshold": CollusionDetector.SYNC_THRESHOLD,
        },
    }


@api_router.post(
    "/security/collusion/check",
    tags=["Status"],
    summary="Check Entity Collusion",
    description="Check collusion indicators for a specific entity. Requires admin key.",
    dependencies=[_ADMIN_KEY],
    responses={
        200: {"description": "Collusion indicators for the entity"},
        **error_responses(_ADMIN_ERRORS),
    },
)
async def check_entity_collusion(
    request: Request,
    entity_id: str,
    ip_address: str | None = None,
):
    """Check collusion indicators for an entity. Requires admin authorization.

    SECURITY: Collusion risk scores and warnings are security-sensitive -
    exposing them lets attackers probe and tune evasion of the detector.
    """
    await _require_admin(request)

    return await asyncio.to_thread(
        CollusionDetector.check_collusion, entity_id, ip_address
    )


class FingerprintRequest(BaseModel):
    """Request for the experimental stock-phrase heuristic."""

    responses: list[
        Annotated[str, Field(max_length=MAX_FINGERPRINT_RESPONSE_CHARS)]
    ] = Field(
        ...,
        min_length=1,
        max_length=20,
        description="Up to 20 text responses to score against the stock-phrase heuristic",
    )


@api_router.post(
    "/security/fingerprint",
    tags=["Status"],
    summary="Stock-Phrase Heuristic (Experimental)",
    description="Scores up to 20 responses against a few stock phrases and a length band loosely associated with four model families. It cannot identify a model or vendor, or establish what kind of system wrote the text, and it names a best match even when no stock phrase matched.",
    dependencies=[_API_KEY],
    responses=error_responses(
        {
            401: "API key missing or invalid",
            403: "The heuristic requires a Pro or Enterprise plan API key",
            503: "API key verification is temporarily unavailable",
        }
    ),
)
async def fingerprint_model(body: FingerprintRequest, request: Request):
    """Analyze responses for callers whose tier includes fingerprinting."""
    api_key = request.headers.get("X-API-Key")
    try:
        key_data = await asyncio.to_thread(RateTier.get_key_data, api_key)
    except RuntimeError as exc:
        operational_metrics.observe_dependency_error("database")
        raise HTTPException(
            status_code=503,
            detail="API key verification is temporarily unavailable; try again shortly",
        ) from exc
    if key_data is None:
        raise HTTPException(status_code=401, detail="API key required")
    tier = key_data.get("tier", "free")
    features = RateTier.get_limits(tier).get("features", [])
    if "fingerprinting" not in features and "all" not in features:
        raise HTTPException(
            status_code=403,
            detail="The stock-phrase heuristic requires a Pro or Enterprise plan API key",
        )
    return ModelFingerprinter.fingerprint(body.responses)


# === Webhook System ===

# Registered webhooks: entity_id -> webhook config
webhooks: dict[str, dict[str, Any]] = {}
# Each change touches the database and then this copy, from a worker thread, so
# two changes must not interleave.
_webhook_changes = Lock()


class WebhookManager:
    """Manage webhook registrations and delivery."""

    EVENTS = ["session.started", "session.completed", "badge.issued", "badge.revoked"]

    @staticmethod
    async def send_webhook(entity_id: str, event: str, payload: dict[str, Any]) -> bool:
        """Send a webhook notification. Returns True if successful."""
        if not entity_id or entity_id not in webhooks:
            return False

        config = webhooks[entity_id]
        url = config.get("url")
        if not url:
            return False

        # Check if this event type is subscribed
        subscribed_events = config.get("events", WebhookManager.EVENTS)
        if event not in subscribed_events:
            return False

        webhook_payload = {
            "event": event,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "entity_id": entity_id,
            "data": payload,
        }

        # Sign the payload if secret is configured
        secret = config.get("secret")
        if secret:
            signature = hmac.new(
                secret.encode(),
                json.dumps(webhook_payload, sort_keys=True).encode(),
                hashlib.sha256,
            ).hexdigest()
            webhook_payload["signature"] = signature

        try:
            import ipaddress
            import socket
            from urllib.parse import urlparse, urlunparse

            import httpx

            # Validate every resolved address immediately before delivery, then
            # connect to one of those exact IPs. Re-resolving the hostname inside
            # the HTTP client would leave a DNS-rebinding TOCTOU gap.
            parsed = urlparse(url)
            hostname = parsed.hostname
            if not hostname:
                return False
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            try:
                loop = asyncio.get_running_loop()
                addrinfos = await loop.getaddrinfo(
                    hostname, port, type=socket.SOCK_STREAM
                )
                resolved: set[str] = set()
                for item in addrinfos:
                    raw_address = item[4][0]
                    if not isinstance(raw_address, str):
                        raise ValueError("DNS resolver returned a non-string address")
                    resolved.add(raw_address.split("%", 1)[0])
                if not resolved:
                    return False
                resolved_ips = {
                    address: ipaddress.ip_address(address) for address in resolved
                }
                blocked = [
                    address for address, ip in resolved_ips.items() if not ip.is_global
                ]
                if blocked:
                    logger.warning(
                        "webhook_blocked_dns_rebind",
                        entity_id=entity_id,
                        webhook_id=hashlib.sha256(url.encode()).hexdigest()[:16],
                    )
                    return False
            except (socket.gaierror, ValueError) as e:
                logger.warning(
                    "webhook_dns_validation_failed",
                    entity_id=entity_id,
                    webhook_id=hashlib.sha256(url.encode()).hexdigest()[:16],
                    error=type(e).__name__,
                )
                return False

            ordered_ips = sorted(
                resolved,
                key=lambda addr: (resolved_ips[addr].version != 4, addr),
            )
            include_port = parsed.port is not None
            host_for_header = f"[{hostname}]" if ":" in hostname else hostname
            host_header = (
                f"{host_for_header}:{port}" if include_port else host_for_header
            )

            async with httpx.AsyncClient(
                timeout=10.0,
                follow_redirects=False,
                trust_env=False,
            ) as client:
                last_connect_error: Exception | None = None
                for resolved_ip in ordered_ips:
                    ip_for_url = (
                        f"[{resolved_ip}]"
                        if resolved_ips[resolved_ip].version == 6
                        else resolved_ip
                    )
                    pinned_netloc = (
                        f"{ip_for_url}:{port}" if include_port else ip_for_url
                    )
                    pinned_url = urlunparse(
                        (
                            parsed.scheme,
                            pinned_netloc,
                            parsed.path or "/",
                            parsed.params,
                            parsed.query,
                            "",
                        )
                    )
                    try:
                        # Stream and discard the body. A webhook recipient controls the
                        # response and must not be able to make the service buffer an
                        # unbounded body merely to inspect its status code.
                        async with client.stream(
                            "POST",
                            pinned_url,
                            json=webhook_payload,
                            headers={"Host": host_header},
                            extensions={"sni_hostname": hostname},
                        ) as response:
                            success = 200 <= response.status_code < 300

                            logger.info(
                                "webhook_sent",
                                entity_id=entity_id,
                                webhook_event=event,
                                webhook_id=hashlib.sha256(url.encode()).hexdigest()[
                                    :16
                                ],
                                status=response.status_code,
                                success=success,
                            )
                            return success
                    except httpx.ConnectError as exc:
                        last_connect_error = exc
                        continue
                if last_connect_error is not None:
                    raise last_connect_error
                return False
        except Exception as e:
            logger.warning(
                "webhook_failed",
                entity_id=entity_id,
                webhook_event=event,
                error=type(e).__name__,
            )
            return False

    @staticmethod
    def register(
        entity_id: str,
        url: str,
        events: list[str] | None = None,
        secret: str | None = None,
    ) -> dict:
        """Register a webhook for an entity."""
        events_list = events or WebhookManager.EVENTS
        config = {
            "url": url,
            "events": events_list,
            "secret": secret,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        # Durable storage first: a failed write must leave an existing
        # registration in place, here as in the database.
        with _webhook_changes:
            if db and not db.save_webhook(entity_id, url, events_list, secret):
                raise RuntimeError("Webhook persistence unavailable")
            webhooks.pop(entity_id, None)
            add_with_limit(webhooks, entity_id, config, MAX_WEBHOOKS)
        return config

    @staticmethod
    def unregister(entity_id: str) -> bool:
        """Unregister a webhook. Raises RuntimeError if storage is unavailable."""
        # Remove durable authority first, or a restart would revive a webhook
        # the caller was told is gone.
        with _webhook_changes:
            stored = bool(db and db.delete_webhook(entity_id, raise_on_error=True))
            return webhooks.pop(entity_id, None) is not None or stored


class WebhookRegisterRequest(BaseModel):
    """Request to register a webhook."""

    entity_id: str = Field(
        ...,
        description="Entity ID to register webhook for",
        max_length=128,
        pattern=_STORABLE_TEXT,
    )
    url: str = Field(
        ...,
        description="Webhook URL to POST events to",
        max_length=512,
        pattern=_STORABLE_TEXT,
    )
    events: list[str] | None = Field(
        None,
        min_length=1,
        max_length=4,
        description="Events to subscribe to (default: all)",
    )
    secret: str | None = Field(
        None, description="Secret for HMAC signing (min 32 chars)"
    )

    @field_validator("secret")
    @classmethod
    def validate_secret(_cls, v: str | None) -> str | None:
        """SECURITY: Ensure webhook secrets have minimum entropy."""
        if v is not None and len(v) < 32:
            raise ValueError(
                "Webhook secret must be at least 32 characters for security"
            )
        return v

    @field_validator("url")
    @classmethod
    def validate_webhook_url(_cls, v: str) -> str:
        """SECURITY: Block SSRF attacks via webhook URLs.

        Prevents requests to:
        - Cloud metadata endpoints (169.254.169.254)
        - Localhost/loopback
        - Private network ranges (10.x, 172.16-31.x, 192.168.x)
        """
        import ipaddress
        from urllib.parse import urlparse

        parsed = urlparse(v)

        # Must be HTTP or HTTPS
        if parsed.scheme not in ("http", "https"):
            raise ValueError("Webhook URL must use HTTP or HTTPS")
        if not parsed.hostname or parsed.username or parsed.password:
            raise ValueError(
                "Webhook URL must have a hostname and cannot include credentials"
            )
        allowed_ports = {80, 443} if not settings.is_production else {443}
        if parsed.port is not None and parsed.port not in allowed_ports:
            raise ValueError("Webhook URL uses a disallowed port")

        # SECURITY: Require HTTPS in production to prevent credential leakage
        if settings.is_production and parsed.scheme != "https":
            raise ValueError("Webhook URL must use HTTPS in production")

        # Block common SSRF targets
        host = parsed.hostname or ""
        host_lower = host.lower()

        # Block localhost
        if host_lower in _BLOCKED_LOCALHOST_HOSTS:
            raise ValueError("Webhook URL cannot target localhost")

        # Block cloud metadata endpoints
        if host_lower in ("169.254.169.254", "metadata.google.internal"):
            raise ValueError("Webhook URL cannot target cloud metadata endpoints")

        # Block private IP ranges
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            # Not an IP address — that's fine, check for suspicious hostnames below
            ip = None

        if ip is not None and not ip.is_global:
            raise ValueError("Webhook URL cannot target private/internal IPs")

        # Block internal network patterns
        internal_patterns = ["internal", ".local", ".localdomain", ".corp", ".lan"]
        if any(pattern in host_lower for pattern in internal_patterns):
            raise ValueError("Webhook URL cannot target internal hostnames")

        return v


@api_router.post(
    "/webhooks/register",
    tags=["Status"],
    summary="Register Webhook",
    description="Store a webhook URL for an entity's session and badge events. Requires an API key that owns the entity. This version delivers no events yet: a quick session's entity label is self-asserted, so it cannot prove which registration it belongs to.",
    dependencies=[_API_KEY],
    responses={
        200: {"description": "Webhook registered"},
        **error_responses(
            {
                400: "Unknown event name",
                401: "API key missing or invalid",
                403: "The API key does not own this entity, or its plan lacks webhooks",
                503: "Webhook or API key storage is temporarily unavailable",
            }
        ),
    },
)
async def register_webhook(body: WebhookRegisterRequest, request: Request):
    """Register a webhook for an entity.

    SECURITY: A webhook discloses session/badge event metadata for an entity and
    causes outbound requests on its behalf, so registration must be authenticated
    and restricted to the entity's owner. The caller must present an X-API-Key
    whose registered entity_id matches the requested entity_id (IDOR protection).
    """
    ip_address = get_remote_address(request)

    # Require an API key that owns the target entity (prevents anonymous IDOR overwrite)
    api_key = request.headers.get("X-API-Key")
    if not api_key:
        raise HTTPException(status_code=401, detail="API key required")

    try:
        key_data = await asyncio.to_thread(RateTier.get_key_data, api_key)
    except RuntimeError as exc:
        operational_metrics.observe_dependency_error("database")
        raise HTTPException(
            status_code=503,
            detail="API key verification is temporarily unavailable; try again shortly",
        ) from exc
    if not key_data:
        raise HTTPException(status_code=401, detail="Invalid API key")

    owned_entity = key_data.get("entity_id")
    if not owned_entity or owned_entity != body.entity_id:
        raise HTTPException(
            status_code=403,
            detail="API key is not authorized to register webhooks for this entity",
        )

    tier = key_data.get("tier", "free")
    features = RateTier.get_limits(tier).get("features", [])
    if "webhooks" not in features and "all" not in features:
        raise HTTPException(
            status_code=403,
            detail="Webhook registration requires a Pro or Enterprise plan API key",
        )

    # Validate events before persisting or auditing registration
    if body.events:
        invalid = [e for e in body.events if e not in WebhookManager.EVENTS]
        if invalid:
            raise HTTPException(status_code=400, detail=f"Invalid events: {invalid}")

    try:
        config = await asyncio.to_thread(
            WebhookManager.register,
            body.entity_id,
            body.url,
            body.events,
            body.secret,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503, detail="Webhook persistence is temporarily unavailable"
        ) from exc

    # SECURITY: Audit all persisted webhook registrations
    logger.info(
        "webhook_registered",
        entity_id=body.entity_id,
        webhook_id=hashlib.sha256(body.url.encode("utf-8")).hexdigest()[:16],
        events=config["events"],
        ip_address=ip_address,
    )
    return {
        "registered": True,
        "entity_id": body.entity_id,
        "events": config["events"],
    }


@api_router.delete(
    "/webhooks/{entity_id}",
    tags=["Status"],
    summary="Unregister Webhook",
    description="Remove a webhook registration. Requires admin key.",
    dependencies=[_ADMIN_KEY],
    responses={
        200: {"description": "Webhook unregistered"},
        **error_responses({404: "Webhook not found"} | _ADMIN_ERRORS),
    },
)
async def unregister_webhook(entity_id: str, request: Request):
    """Unregister a webhook. Requires admin authorization.

    SECURITY: Deleting another entity's webhook is a denial-of-service against
    that entity's event delivery, so removal requires an admin API key.
    """
    ip_address = await _require_admin(request)

    try:
        removed = await asyncio.to_thread(WebhookManager.unregister, entity_id)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503, detail="Webhook persistence is temporarily unavailable"
        ) from exc
    if removed:
        # SECURITY: Audit all webhook deletions
        logger.info(
            "webhook_unregistered",
            entity_id=entity_id,
            ip_address=ip_address,
        )
        return {"unregistered": True, "entity_id": entity_id}
    raise HTTPException(status_code=404, detail="Webhook not found")


@api_router.get(
    "/webhooks/events",
    tags=["Status"],
    summary="List Webhook Events",
    description="List available webhook event types.",
)
async def list_webhook_events():
    """List available webhook events."""
    return {"events": WebhookManager.EVENTS}


# === API Key Management ===


class RegisterKeyRequest(BaseModel):
    """Request to register an API key."""

    tier: str = Field(
        ...,
        description="Rate-limit plan: free, pro, or enterprise (not a METTLE credential tier)",
    )
    entity_id: str | None = Field(
        None,
        max_length=128,
        pattern=_STORABLE_TEXT,
        description="Associated entity ID",
    )


class RevokeKeyRequest(BaseModel):
    """Request to revoke an API key without placing it in the URL."""

    api_key: str = Field(..., min_length=16, max_length=512)
    reason: str = Field(..., min_length=10, max_length=500)


@api_router.post(
    "/keys/register",
    tags=["Status"],
    summary="Register API Key",
    description="Register a new API key with a rate-limit plan (admin only).",
    dependencies=[_ADMIN_KEY],
    responses=error_responses({400: "Unknown rate plan"} | _ADMIN_ERRORS),
)
async def register_api_key(
    request: Request,
    body: RegisterKeyRequest,
):
    """Register a new API key. Requires admin key."""
    await _require_admin(request, unauthorized_detail="Admin key required")

    # Generate new API key
    new_key = f"mtl_{secrets.token_hex(16)}"

    try:
        key_data = await asyncio.to_thread(
            RateTier.register_key, new_key, body.tier, body.entity_id
        )
        logger.info("api_key_registered", tier=body.tier, entity_id=body.entity_id)
        return {
            "api_key": new_key,
            "tier": body.tier,
            "limits": RateTier.get_limits(body.tier),
            **key_data,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@api_router.post(
    "/keys/revoke",
    tags=["Status"],
    summary="Revoke API Key",
    description="Revoke an API key immediately (admin only).",
    dependencies=[_ADMIN_KEY],
    responses={
        200: {"description": "API key revoked"},
        **error_responses({404: "API key not found"} | _ADMIN_ERRORS),
    },
)
@limiter.limit("10/minute")
async def revoke_api_key(request: Request, body: RevokeKeyRequest):
    """Revoke a digest-backed API key without exposing it in logs or URLs."""
    await _require_admin(request, unauthorized_detail="Admin key required")

    try:
        key_data = await asyncio.to_thread(RateTier.revoke_key, body.api_key)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503, detail="API key persistence unavailable"
        ) from exc
    if key_data is None:
        raise HTTPException(status_code=404, detail="API key not found")

    logger.info(
        "api_key_revoked",
        tier=key_data.get("tier"),
        entity_id=key_data.get("entity_id"),
        reason=body.reason,
    )
    return {
        "revoked": True,
        "tier": key_data.get("tier"),
        "entity_id": key_data.get("entity_id"),
    }


@api_router.get(
    "/keys/tiers",
    tags=["Status"],
    summary="List Rate Plans",
    description="Get the available rate-limit plans and their limits. `sessions_per_day` is counted per API key, or per client address without one; `-1` means unlimited. `answers_per_minute` is counted per client address and is the same on every plan.",
)
async def list_tiers():
    """List available rate limiting tiers."""
    return {"tiers": RateTier.TIERS}


# === Static Files (Web UI) ===
# Mount static files using absolute path for Render compatibility
@app.get("/static/docs.html", include_in_schema=False)
@app.head("/static/docs.html", include_in_schema=False)
async def redirect_legacy_guide():
    """Redirect the previous documentation URL to its canonical route."""
    return RedirectResponse(url="/guide", status_code=308)


class SafeStaticFiles(StaticFiles):
    """Serve static assets while rejecting hidden dotfiles such as .DS_Store."""

    async def get_response(self, path: str, scope: Any) -> Response:
        parts = [part for part in path.replace("\\", "/").split("/") if part]
        if any(part.startswith(".") for part in parts):
            raise StarletteHTTPException(status_code=404)
        return await super().get_response(path, scope)


if _static_dir.exists():
    app.mount("/static", SafeStaticFiles(directory=str(_static_dir)), name="static")


# === Mount API Router ===
app.include_router(api_router)

# === Mount METTLE Router (12-suite sessions, VCP attestation, Ed25519 signing) ===
from mettle.router import router as mettle_router  # noqa: E402 — intentional late import; router depends on app being fully constructed

app.include_router(mettle_router)


def _etag_matches(if_none_match: str, etag: str) -> bool:
    """Compare If-None-Match against an ETag using RFC 9110 weak comparison."""
    target = etag.removeprefix("W/").strip()
    for candidate in if_none_match.split(","):
        etag_value = candidate.strip()
        if etag_value == "*" or etag_value.removeprefix("W/").strip() == target:
            return True
    return False


def _conditional_file_response(
    request: Request,
    path: Path,
    *,
    media_type: str | None = None,
) -> Response:
    """Serve a public file with RFC 9110 If-None-Match 304 Not Modified support."""
    stat_result = path.stat()
    response = FileResponse(str(path), stat_result=stat_result, media_type=media_type)
    etag = response.headers.get("etag")
    if_none_match = request.headers.get("if-none-match")
    if etag and if_none_match and _etag_matches(if_none_match, etag):
        accepts_gzip = _accepts_gzip(request.headers.get("accept-encoding", ""))
        response_etag = (
            f"W/{etag}"
            if accepts_gzip
            and stat_result.st_size >= _STATIC_GZIP_MIN_BYTES
            and not etag.startswith("W/")
            else etag
        )
        headers = {"ETag": response_etag, "Vary": "Accept-Encoding"}
        if last_modified := response.headers.get("last-modified"):
            headers["Last-Modified"] = last_modified
        return Response(status_code=304, headers=headers)
    return response


# === Root serves UI ===
@app.get("/", include_in_schema=False)
@app.head("/", include_in_schema=False)
async def serve_ui(request: Request):
    """Serve the web UI at root."""
    if _static_dir.exists():
        return _conditional_file_response(request, _static_dir / "index.html")
    # Fallback to API redirect if no static files
    return RedirectResponse(url="/api")


# Legacy /ui redirect for backwards compatibility
@app.get("/ui", include_in_schema=False)
async def redirect_legacy_ui():
    """Redirect legacy /ui to root."""
    return RedirectResponse(url="/", status_code=301)


# === Static Page Routes ===
@app.get("/guide", include_in_schema=False)
@app.head("/guide", include_in_schema=False)
async def serve_guide(request: Request):
    """Serve the human-readable integration guide."""
    if _static_dir.exists():
        return _conditional_file_response(request, _static_dir / "docs.html")
    return RedirectResponse(url="/")


@app.get("/about", include_in_schema=False)
@app.head("/about", include_in_schema=False)
async def serve_about(request: Request):
    """Serve the about page."""
    if _static_dir.exists():
        return _conditional_file_response(request, _static_dir / "about.html")
    return RedirectResponse(url="/")


@app.get("/test", include_in_schema=False)
@app.head("/test", include_in_schema=False)
async def serve_test(request: Request):
    """Serve the quick screening page."""
    if _static_dir.exists():
        return _conditional_file_response(request, _static_dir / "test.html")
    return RedirectResponse(url="/")


# === Public site description ===
@app.get("/llms.txt", include_in_schema=False)
@app.head("/llms.txt", include_in_schema=False)
async def llms(request: Request):
    """Serve the committed public site description as plain text."""
    llms_path = _static_dir / "llms.txt"
    if llms_path.is_file():
        return _conditional_file_response(request, llms_path, media_type="text/plain")
    raise HTTPException(status_code=404, detail="Not found")


@app.get("/indexnow-key.txt", include_in_schema=False)
@app.head("/indexnow-key.txt", include_in_schema=False)
async def indexnow_key(request: Request):
    """Serve the public search-engine ownership-verification file."""
    key_path = _static_dir / "indexnow-key.txt"
    if key_path.is_file():
        return _conditional_file_response(request, key_path, media_type="text/plain")
    raise HTTPException(status_code=404, detail="Not found")


# === SEO Endpoints ===
@app.get("/sitemap.xml", include_in_schema=False)
@app.head("/sitemap.xml", include_in_schema=False)
async def sitemap(request: Request):
    """Serve the same committed sitemap validated by the static-site checker."""
    if _static_dir.exists():
        return _conditional_file_response(
            request, _static_dir / "sitemap.xml", media_type="application/xml"
        )
    return Response(
        content="<?xml version='1.0'?><urlset></urlset>",
        media_type="application/xml",
    )


@app.get("/robots.txt", include_in_schema=False)
@app.head("/robots.txt", include_in_schema=False)
async def robots(request: Request):
    """Serve robots.txt for search engine crawlers."""
    if _static_dir.exists():
        return _conditional_file_response(
            request, _static_dir / "robots.txt", media_type="text/plain"
        )
    return Response(
        content="User-agent: *\nAllow: /\nSitemap: https://mettle.sh/sitemap.xml",
        media_type="text/plain",
    )


# Browsers, feed readers and link previews ask for this path without reading a page.
@app.get("/favicon.ico", include_in_schema=False)
@app.head("/favicon.ico", include_in_schema=False)
async def favicon(request: Request):
    """Serve the site icon at the path clients try by default."""
    icon_path = _static_dir / "favicon.ico"
    if icon_path.is_file():
        return _conditional_file_response(request, icon_path)
    raise HTTPException(status_code=404, detail="Not found")


if __name__ == "__main__":
    import uvicorn

    # Uvicorn's own logging set-up would replace the handlers configured above.
    uvicorn.run(
        app,
        host=_BIND_ALL_INTERFACES,
        port=8000,
        log_config=None,
        log_level="info",
    )
