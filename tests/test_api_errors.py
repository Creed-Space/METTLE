"""Every failure a client can meet is typed, bounded and says when to retry."""

from __future__ import annotations

import io
import json
import logging
import subprocess
import sys
from collections.abc import MutableMapping
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import structlog
from fastapi.testclient import TestClient

import main
from mettle.errors import ERROR_CODES_BY_STATUS, error_responses


def _seconds_to_midnight_utc() -> float:
    now = datetime.now(timezone.utc)
    midnight = (now + timedelta(days=1)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    return (midnight - now).total_seconds()


def _printed(record: logging.LogRecord) -> dict[str, Any]:
    """The line an operator would read for this record."""
    line = main._log_handler.format(record)
    assert "\n" not in line
    return json.loads(line)


@pytest.fixture
def broken_route(monkeypatch: pytest.MonkeyPatch) -> str:
    """Make one real route fail in a way nothing expects."""

    def explode(_difficulty: Any) -> Any:
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(main, "generate_challenge_set", explode)
    return "/api/session/start"


def test_unexpected_failure_keeps_the_documented_error_contract(
    broken_route: str,
) -> None:
    http = TestClient(main.app, raise_server_exceptions=False)
    response = http.post(broken_route, json={}, headers={"X-Request-ID": "trace-me"})

    assert response.status_code == 500
    assert response.json() == {
        "detail": "Internal server error",
        "code": "internal_error",
    }
    assert response.headers["X-Request-ID"] == "trace-me"
    assert response.headers["Cache-Control"] == "no-store"
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert "secret internal detail" not in response.text


def test_a_request_id_finds_its_request_in_the_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    reply = TestClient(main.app).post(
        "/api/session/start",
        json={"entity_id": "respondent-label"},
        headers={"X-Request-ID": "trace-me"},
    )
    assert reply.status_code == 200

    events = [_printed(entry) for entry in caplog.records if entry.name == "main"]
    assert {event["request_id"] for event in events} == {"trace-me"}
    completed = [e for e in events if e["event"] == "http_request_completed"]
    assert [(e["route"], e["status_code"]) for e in completed] == [
        ("/api/session/start", 200)
    ]
    # Neither the respondent's label nor the bearer it was given is written.
    assert "respondent-label" not in caplog.text
    assert reply.json()["session_token"] not in caplog.text
    # Libraries log whole request URLs at this level, so it is not theirs.
    assert not logging.getLogger("httpx").isEnabledFor(logging.INFO)


def test_served_assets_do_not_bury_requests_in_the_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    http = TestClient(main.app)
    assert http.get("/static/style.css").status_code == 200
    assert http.get("/static/missing.css").status_code == 404
    assert http.get("/about").status_code == 200

    # The page and the missing asset are worth a line; the asset that was served is not.
    statuses = [
        entry["status_code"]
        for entry in map(_printed, caplog.records)
        if entry["event"] == "http_request_completed"
    ]
    assert statuses == [404, 200]


def test_module_logs_keep_their_details_and_never_quote_an_exception(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log = logging.getLogger("mettle.router")
    structlog.contextvars.bind_contextvars(request_id="trace-me")
    try:
        log.info("METTLE session created", extra={"session_id": "abc"})
        try:
            dsn = "postgresql://user:hunter2@db refused"  # pragma: allowlist secret
            raise RuntimeError(dsn) from OSError()
        except RuntimeError:
            log.error("METTLE verification failed", exc_info=True)
        created, failed = map(_printed, caplog.records)
    finally:
        structlog.contextvars.clear_contextvars()

    assert (created["event"], created["session_id"]) == (
        "METTLE session created",
        "abc",
    )
    assert (created["level"], created["logger"]) == ("info", "mettle.router")
    assert created["request_id"] == failed["request_id"] == "trace-me"

    # Which exception and where, for whoever has to fix it; never what it said.
    assert (failed["error"], failed["cause"]) == ("RuntimeError", "OSError")
    assert failed["traceback"][-1].startswith("test_api_errors.py:")
    assert "hunter2" not in json.dumps(failed)


def test_web_server_log_never_quotes_an_unhandled_exception() -> None:
    # As `uvicorn main:app` does: set up logging first, then import the application.
    script = """
import logging, uvicorn
uvicorn.Config("main:app").load()
try:
    raise RuntimeError("postgresql://user:hunter2@db refused")  # pragma: allowlist secret
except RuntimeError as exc:
    logging.getLogger("uvicorn.error").error("Exception in ASGI application", exc_info=exc)
logging.getLogger("uvicorn.access").info(
    '%s - "%s %s HTTP/%s" %d', "192.0.2.1:9", "POST", "/check?entity_id=hunter2&b=1", "1.1", 200
)
"""
    run = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120
    )
    assert run.returncode == 0, run.stderr
    assert "hunter2" not in run.stderr + run.stdout
    failed = json.loads(run.stderr.splitlines()[-1])
    assert failed["event"] == "Exception in ASGI application"
    assert failed["error"] == "RuntimeError"
    # The access line keeps the path and loses the query, which can name a person.
    assert json.loads(run.stdout)["event"] == '192.0.2.1:9 - "POST /check HTTP/1.1" 200'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("part", "event"),
    [
        ("Database", "database_initialization_failed"),
        ("Redis", "redis_unavailable"),
    ],
)
async def test_a_failed_start_names_its_cause_without_quoting_it(
    monkeypatch: pytest.MonkeyPatch, part: str, event: str
) -> None:
    log = io.StringIO()
    monkeypatch.setattr(main._log_handler, "stream", log)
    refused = OSError("//user:hunter2@host refused")
    storage = MagicMock()
    if part == "Database":
        storage.init_db.side_effect = refused
    monkeypatch.setattr(main, "db", storage)
    monkeypatch.setattr(main, "_restore_persistent_runtime_state", MagicMock())
    production = {"environment": "production", "redis_url": "rediss://host"}
    monkeypatch.setattr(main, "settings", main.settings.model_copy(update=production))
    monkeypatch.setattr("redis.asyncio.from_url", MagicMock(side_effect=refused))
    # Failing to start turns this off for the whole process; put it back after.
    monkeypatch.setattr(main, "private_data_retention_healthy", True)
    sent: list[MutableMapping[str, Any]] = []

    async def receive() -> dict[str, Any]:
        return {"type": "lifespan.startup"}

    async def send(message: MutableMapping[str, Any]) -> None:
        sent.append(message)

    with pytest.raises(RuntimeError, match=f"{part} initialization failed"):
        await main.app({"type": "lifespan"}, receive, send)

    # The server prints this message as it stands.
    assert sent[0]["type"] == "lifespan.startup.failed"
    assert f"{part} initialization failed" in sent[0]["message"]
    assert "hunter2" not in sent[0]["message"]
    logged = json.loads(log.getvalue().splitlines()[-1])
    assert logged["event"] == event
    assert logged["error"] == "OSError"
    assert "hunter2" not in log.getvalue()


def test_any_asset_version_in_the_address_gets_a_normal_answer() -> None:
    http = TestClient(main.app)
    for version in ("%C3%A9", "0" * 12, "", "%00"):
        response = http.get(f"/static/style.css?v={version}")
        assert response.status_code == 200, version
        # Only the version this server is running may be cached for good.
        assert response.headers["Cache-Control"] == "public, max-age=0, must-revalidate"
        assert response.headers["X-Content-Type-Options"] == "nosniff"


def test_unexpected_failure_still_reaches_logging_and_the_server(
    broken_route: str,
) -> None:
    with pytest.raises(RuntimeError, match="secret internal detail"):
        TestClient(main.app).post(broken_route, json={})


@pytest.mark.asyncio
async def test_failure_after_the_response_started_is_not_answered_twice() -> None:
    sent: list[dict[str, Any]] = []

    async def half_sent(_scope: Any, _receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        raise RuntimeError("mid-stream")

    async def capture(message: dict[str, Any]) -> None:
        sent.append(message)

    with pytest.raises(RuntimeError, match="mid-stream"):
        await main.UnexpectedErrorMiddleware(half_sent)(
            {"type": "http"}, lambda: None, capture
        )
    assert [message["type"] for message in sent] == ["http.response.start"]


def test_daily_limit_says_when_it_resets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(main.RateTier.TIERS["free"], "sessions_per_day", 1)
    http = TestClient(main.app)
    assert http.post("/api/session/start", json={}).status_code == 200
    refused = http.post("/api/session/start", json={})

    assert refused.status_code == 429
    assert refused.json()["code"] == "rate_limited"
    wait = int(refused.headers["Retry-After"])
    assert abs(wait - _seconds_to_midnight_utc()) <= 60


def test_keyed_daily_limit_says_when_it_resets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(main.RateTier.TIERS["pro"], "sessions_per_day", 1)
    api_key = "retry-after-key"  # pragma: allowlist secret
    main.RateTier.register_key(api_key, "pro", "owner")
    http = TestClient(main.app)
    for path, body in (
        ("/api/session/start", {}),
        ("/api/session/batch", {"entity_ids": ["a"]}),
    ):
        response = http.post(path, json=body, headers={"X-API-Key": api_key})
    assert response.status_code == 429
    assert int(response.headers["Retry-After"]) >= 1


def test_storage_outage_is_not_reported_as_a_quota() -> None:
    error = main._session_quota_error("API key usage persistence unavailable")
    assert error.status_code == 503
    assert error.headers is None


def test_per_minute_limit_says_when_the_window_reopens() -> None:
    http = TestClient(main.app)
    for _ in range(100):
        response = http.post("/api/badge/verify", json={"token": "x"})
        assert response.status_code == 200
    refused = http.post("/api/badge/verify", json={"token": "x"})
    assert refused.status_code == 429
    assert 1 <= int(refused.headers["Retry-After"]) <= 61
    assert refused.json()["code"] == "rate_limited"


def test_retry_hint_survives_a_limiter_outage() -> None:
    def unavailable(*_args: Any) -> Any:
        raise ConnectionError("limiter storage is down")

    limit = SimpleNamespace(get_expiry=lambda: 60)
    request = SimpleNamespace(
        state=SimpleNamespace(view_rate_limit=(limit, ["caller", "route"])),
        app=SimpleNamespace(
            state=SimpleNamespace(
                limiter=SimpleNamespace(
                    limiter=SimpleNamespace(get_window_stats=unavailable)
                )
            )
        ),
    )
    assert main._rate_window_reset_seconds(request) == 60  # type: ignore[arg-type]


def test_browsers_on_other_origins_can_read_the_retry_hint() -> None:
    response = TestClient(main.app).get(
        "/api/health", headers={"Origin": "https://client.example"}
    )
    assert "Retry-After" in response.headers["Access-Control-Expose-Headers"]


def test_admin_backoff_never_asks_for_zero_seconds() -> None:
    address = "203.0.113.7"
    main._admin_auth_failures[address] = [main.time.time() - 1.5] * (
        main._ADMIN_AUTH_MAX_FAILURES
    )
    try:
        allowed, wait = main.check_admin_auth_rate_limit(address)
    finally:
        main._admin_auth_failures.pop(address, None)
    assert allowed is False
    assert wait == 1


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/api/session/start", {"entity_id": "bad\x00label"}),
        ("/api/webhooks/register", {"entity_id": "x\x00", "url": "https://e.com/h"}),
        ("/api/webhooks/register", {"entity_id": "x", "url": "https://e.com/\x00"}),
        (
            "/api/webhooks/register",
            {"entity_id": "x", "url": f"https://e.com/{'h' * 512}"},
        ),
        ("/api/keys/register", {"tier": "pro", "entity_id": "e" * 129}),
        (
            "/api/badge/revoke",
            {"jti": "a" * 32, "reason": "r" * 20, "entity_id": "e" * 129},
        ),
    ],
)
def test_text_the_database_cannot_hold_is_a_validation_error(
    path: str, body: dict[str, Any]
) -> None:
    response = TestClient(main.app).post(path, json=body)
    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"


def test_half_a_character_in_a_badge_token_is_a_validation_error() -> None:
    """JSON can carry a lone surrogate, which has no UTF-8 form to check."""
    http = TestClient(main.app)
    for path in ("/api/badge/verify", "/api/badge/revoke"):
        response = http.post(
            path,
            content=b'{"token": "\\ud800abc", "reason": "a reason that is long enough"}',
            headers={
                "Content-Type": "application/json",
                "X-Admin-Key": "test-admin-key-for-mettle-testing-only",
            },
        )
        assert response.status_code == 422, path
        assert response.json()["code"] == "validation_error"


@pytest.mark.parametrize(
    "evidence", ['{"score": NaN}', '{"score": 1e999}', '{"note": "\\ud800"}']
)
def test_evidence_the_audit_list_could_not_return_is_refused(evidence: str) -> None:
    """A stored value that cannot be sent back would break the whole audit list."""
    body = '{"token": "any", "reason": "a reason that is long enough", "evidence": %s}'
    response = TestClient(main.app).post(
        "/api/badge/revoke",
        content=(body % evidence).encode(),
        headers={
            "Content-Type": "application/json",
            "X-Admin-Key": "test-admin-key-for-mettle-testing-only",
        },
    )
    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"


# ---- The OpenAPI document describes those failures ----


def _operations() -> list[tuple[str, dict[str, Any]]]:
    schema = main.app.openapi()
    return [
        (f"{method.upper()} {path}", operation)
        for path, methods in schema["paths"].items()
        for method, operation in methods.items()
    ]


def test_documented_errors_share_one_body() -> None:
    for name, operation in _operations():
        for status, response in operation["responses"].items():
            if int(status) < 400 or status == "422":
                continue
            schema = response["content"]["application/json"]["schema"]
            assert schema == {"$ref": "#/components/schemas/ApiError"}, (name, status)
            if status == "429":
                assert "Retry-After" in response["headers"], name


def test_secured_routes_document_a_refused_credential() -> None:
    for name, operation in _operations():
        required = operation.get("security")
        if required and {} not in required:
            assert "401" in operation["responses"], name


def test_validation_errors_document_their_code() -> None:
    schemas = main.app.openapi()["components"]["schemas"]
    assert "code" in schemas["HTTPValidationError"]["properties"]


def test_error_helper_uses_known_categories() -> None:
    documented = error_responses({409: "Busy", 429: "Slow down"})
    assert set(documented) <= set(ERROR_CODES_BY_STATUS)
    assert "headers" not in documented[409]
