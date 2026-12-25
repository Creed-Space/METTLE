"""A client that loses a response, or collides with itself, can still carry on."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

import main
from mettle import session_manager
from mettle.continuity import CONTINUITY_CHALLENGE_KEY
from mettle.presence import answer_hash, submission_signing_bytes
from mettle.session_manager import (
    ACTIVE_SESSION_TTL,
    EXPIRY_GRACE,
    SessionBusyError,
    SessionForbiddenError,
    SessionManager,
    _LOCK_RELEASE_SCRIPT,
    _LOCKED_WRITE_SCRIPT,
    _key,
    _rate_key,
)
from scripts.testing.solver import solve_challenge
from tests.test_legacy_session_store import FakeRedis as LockingRedis
from tests.test_presence_protocol import (  # noqa: F401 - fixtures used by name
    _answers_with_continuity,
    _keypair,
    _sign,
    client as presence_client,
    signing_state,
)
from tests.test_session_manager import FakeRedis


# ---- Authenticated sessions ----


class LockableRedis(FakeRedis):
    """The session double, plus the commands that the session lock runs."""

    def __init__(self) -> None:
        super().__init__()
        self.locks: dict[str, str] = {}
        self.lock_requests: list[str] = []

    async def set(self, key: str, value: str, *, nx: bool, ex: int) -> bool:
        assert nx and ex > 0
        self.lock_requests.append(key)
        return self.locks.setdefault(key, value) == value

    async def eval(self, script: str, _numkeys: int, *args: Any) -> int:
        if script == _LOCKED_WRITE_SCRIPT:
            key, lock_key, token, value, ttl = args
            if self.locks.get(lock_key) != token:
                return 0
            await self.setex(key, ttl, value)
            return 1
        if script != _LOCK_RELEASE_SCRIPT:
            return 0  # The quota scripts, which run against real Redis elsewhere.
        key, token = args
        return int(self.locks.get(key) == token and bool(self.locks.pop(key)))


@pytest.mark.asyncio
async def test_a_stranger_cannot_hold_the_owners_lock() -> None:
    """Knowing a session's ID must not be enough to make its owner wait."""
    redis = LockableRedis()
    manager = SessionManager(redis)
    session_id, _, _ = await manager.create_session(
        "owner", ["adversarial", "novel-reasoning"]
    )

    assert await manager.cancel_session(session_id, "stranger") is False
    with pytest.raises(SessionForbiddenError):
        await manager.verify_single_shot(
            session_id, "adversarial", {}, expected_user_id="stranger"
        )
    with pytest.raises(SessionForbiddenError):
        await manager.submit_round_answer(
            session_id, 1, {}, expected_user_id="stranger"
        )
    assert redis.lock_requests == []

    assert await manager.cancel_session(session_id, "owner") is True
    assert redis.lock_requests == [_key(session_id, "lock")]
    assert redis.locks == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["cancel", "suite", "round", "expiry"])
async def test_a_request_that_lost_its_lock_cannot_overwrite_the_session(
    monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    """The lock can vanish early, as when Redis fails over to a lagging replica."""
    redis = LockableRedis()
    manager = SessionManager(redis)
    suite = "novel-reasoning" if change == "round" else "adversarial"
    session_id, _, _ = await manager.create_session("owner", [suite])
    write = manager._write_session

    async def write_after_another_request(*args: Any) -> None:
        newer = await manager.get_session(session_id)
        redis.locks.clear()
        await redis.setex(_key(session_id), 60, json.dumps({**(newer or {}), "n": 1}))
        await write(*args)

    monkeypatch.setattr(manager, "_write_session", write_after_another_request)
    if change == "expiry":
        await _age_past_budget(redis, manager, session_id)
        session = await manager.get_session(session_id)
        assert session is not None
        await manager.settle_time_budget(session)
    else:
        with pytest.raises(SessionBusyError):
            if change == "cancel":
                await manager.cancel_session(session_id, "owner")
            elif change == "suite":
                await manager.verify_single_shot(session_id, suite, {})
            else:
                served = await manager.get_session_answers(session_id)
                assert served is not None
                blank: dict[str, Any] = {
                    name: {} for name in served[suite]["challenges"]
                }
                await manager.submit_round_answer(session_id, 1, blank)

    kept = await manager.get_session(session_id)
    assert kept is not None and kept["n"] == 1
    assert await manager.get_session_answers(session_id) is not None


@pytest.mark.asyncio
async def test_one_failed_refresh_does_not_cancel_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    redis = AsyncMock()
    redis.eval.side_effect = [RedisConnectionError("one dropped packet"), 1, 0]
    monkeypatch.setattr(session_manager.asyncio, "sleep", AsyncMock())
    owner = MagicMock()

    await SessionManager(redis)._refresh_session_lock("lock-key", "token", owner)

    # It tried again, renewed the lock, and gave up only when the lock was gone.
    assert redis.eval.await_count == 3
    owner.cancel.assert_called_once_with()


@pytest.mark.asyncio
async def test_a_second_cancellation_still_releases_the_session_lock() -> None:
    class Unhurried(LockableRedis):
        async def eval(self, script: str, numkeys: int, *args: Any) -> int:
            await asyncio.sleep(0.01)
            return await super().eval(script, numkeys, *args)

    redis = Unhurried()
    entered = asyncio.Event()

    async def hold_lock() -> None:
        async with SessionManager(redis)._session_lock("session-1"):
            entered.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(hold_lock())
    await entered.wait()
    task.cancel()
    await asyncio.sleep(0)  # The clean-up has started and is waiting on something.
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    for _ in range(200):
        if not redis.locks:
            break
        await asyncio.sleep(0.01)
    assert redis.locks == {}


@pytest.mark.asyncio
async def test_a_lock_that_cannot_be_released_does_not_hide_a_saved_result() -> None:
    class NoRelease(LockableRedis):
        async def eval(self, script: str, numkeys: int, *args: Any) -> int:
            if script == _LOCK_RELEASE_SCRIPT:
                raise RedisConnectionError("gone")
            return await super().eval(script, numkeys, *args)

    manager = SessionManager(NoRelease())
    session_id, _, _ = await manager.create_session("owner", ["adversarial"])

    assert await manager.cancel_session(session_id, "owner") is True


async def _age_past_budget(
    redis: Any, manager: SessionManager, session_id: str
) -> None:
    session = await manager.get_session(session_id)
    assert session is not None
    session["start_time"] = time.time() - session["time_budget_ms"] / 1000 - 1
    await redis.setex(_key(session_id), ACTIVE_SESSION_TTL, json.dumps(session))


@pytest.mark.asyncio
async def test_a_long_session_stays_readable_after_its_budget_ends() -> None:
    """The record must not vanish at the moment its budget runs out."""
    redis = FakeRedis()
    manager = SessionManager(redis)
    session_id, _, meta = await manager.create_session("owner", ["all"])
    budget_s = meta["time_budget_ms"] / 1000
    assert budget_s > ACTIVE_SESSION_TTL  # otherwise the usual lifetime covers it
    for key in (_key(session_id), _rate_key("owner", "active")):
        assert redis._ttls[key] >= budget_s + EXPIRY_GRACE
    # Every later write keeps the original end instead of cutting into it.
    assert manager._remaining_active_ttl(meta) > budget_s


@pytest.mark.asyncio
async def test_reading_an_out_of_time_session_records_its_expiry() -> None:
    redis = FakeRedis()
    manager = SessionManager(redis)
    session_id, _, _ = await manager.create_session("owner", ["adversarial"])
    await _age_past_budget(redis, manager, session_id)

    stale = await manager.get_session(session_id)
    assert stale is not None and stale["status"] == "challenges_generated"
    settled = await manager.settle_time_budget(stale)

    assert settled["status"] == "expired"
    stored = await manager.get_session(session_id)
    assert stored is not None and stored["status"] == "expired"
    # The quota slot and the expected answers go at the same moment.
    assert session_id not in redis._sets.get(_rate_key("owner", "active"), set())
    assert await manager.get_session_answers(session_id) is None


@pytest.mark.asyncio
async def test_reading_a_live_session_changes_nothing() -> None:
    redis = FakeRedis()
    manager = SessionManager(redis)
    session_id, _, _ = await manager.create_session("owner", ["adversarial"])
    before = await redis.get(_key(session_id))
    session = await manager.get_session(session_id)
    assert session is not None
    assert await manager.settle_time_budget(session) is session
    assert await redis.get(_key(session_id)) == before


@pytest.mark.asyncio
async def test_a_read_leaves_the_outcome_to_the_request_holding_the_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    redis = FakeRedis()
    manager = SessionManager(redis)
    session_id, _, _ = await manager.create_session("owner", ["adversarial"])
    await _age_past_budget(redis, manager, session_id)
    stale = await manager.get_session(session_id)
    assert stale is not None

    def held(_session_id: str) -> Any:
        raise SessionBusyError("Session operation already in progress")

    monkeypatch.setattr(manager, "_session_lock", held)
    assert (await manager.settle_time_budget(stale))["status"] == "challenges_generated"


@pytest.mark.asyncio
async def test_latest_round_feedback_repeats_the_issued_next_round() -> None:
    redis = FakeRedis()
    manager = SessionManager(redis)
    session_id, _, _ = await manager.create_session("owner", ["novel-reasoning"])
    answers = await manager.get_session_answers(session_id)
    assert answers is not None
    challenge_names = list(answers["novel-reasoning"]["challenges"])
    sent = await manager.submit_round_answer(
        session_id, 1, {name: {} for name in challenge_names}
    )
    clock = (await manager.get_session(session_id) or {})["round_started_at"]

    feedback = await manager.get_round_feedback(session_id, 1)

    assert feedback is not None
    assert feedback["next_round_data"] == sent["next_round_data"]
    assert feedback["accuracy"] == sent["accuracy"]
    assert (await manager.get_session(session_id) or {})["round_started_at"] == clock
    # Once round 2 is in, round 1 has no outstanding successor to repeat.
    await manager.submit_round_answer(
        session_id, 2, {name: {} for name in challenge_names}
    )
    older = await manager.get_round_feedback(session_id, 1)
    assert older is not None and older["next_round_data"] is None


@pytest.mark.asyncio
async def test_finished_or_expired_rounds_offer_no_next_prompt() -> None:
    redis = FakeRedis()
    manager = SessionManager(redis)
    session_id, _, _ = await manager.create_session("owner", ["novel-reasoning"])
    answers = await manager.get_session_answers(session_id)
    assert answers is not None
    names = list(answers["novel-reasoning"]["challenges"])
    await manager.submit_round_answer(session_id, 1, {name: {} for name in names})
    await _age_past_budget(redis, manager, session_id)
    stored = await manager.get_session(session_id)
    assert stored is not None
    session = await manager.settle_time_budget(stored)
    feedback = await manager.get_round_feedback(session_id, 1, session=session)
    assert feedback is not None and feedback["next_round_data"] is None


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("DELETE", "", None),
        ("POST", "/verify", {"suite": "adversarial", "answers": {}}),
        ("POST", "/rounds/1/answer", {"answers": {}}),
    ],
)
def test_a_busy_session_is_a_conflict_not_a_failure(
    presence_client: TestClient,  # noqa: F811 - fixture
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    path: str,
    body: dict[str, Any] | None,
) -> None:
    created = presence_client.post(
        "/api/mettle/sessions", json={"suites": ["adversarial", "novel-reasoning"]}
    )
    assert created.status_code == 201

    def held(_self: SessionManager, _session_id: str) -> Any:
        raise SessionBusyError("Session operation already in progress")

    monkeypatch.setattr(SessionManager, "_session_lock", held)
    response = presence_client.request(
        method,
        f"/api/mettle/sessions/{created.json()['session_id']}{path}",
        json=body,
    )
    assert response.status_code == 409
    assert "still being processed" in response.json()["detail"]


def test_a_busy_presentation_challenge_is_a_conflict(
    presence_client: TestClient,  # noqa: F811 - fixture
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.test_presence_protocol import _complete_presence_session

    holder_key, public_key_pem = _keypair()
    attestation = _complete_presence_session(
        presence_client, holder_key, public_key_pem
    )
    issued = presence_client.post(
        "/api/mettle/presentation-challenges",
        json={
            "credential_jti": attestation["metadata"]["jti"],
            "audience": attestation["metadata"]["audience"],
        },
    ).json()

    def held(_self: SessionManager, _session_id: str) -> Any:
        raise SessionBusyError("Session operation already in progress")

    monkeypatch.setattr(SessionManager, "_session_lock", held)
    response = presence_client.post(
        "/api/mettle/presentations/verify",
        json={
            "challenge_id": issued["challenge_id"],
            "attestation": attestation,
            "holder_signature": _sign(holder_key, b"not reached"),
        },
    )
    assert response.status_code == 409, response.text


def test_presence_status_repeats_the_challenge_whose_response_was_lost(
    presence_client: TestClient,  # noqa: F811 - fixture
) -> None:
    holder_key, public_key_pem = _keypair()
    created = presence_client.post(
        "/api/mettle/sessions",
        json={
            "suites": ["adversarial", "native"],
            "presence": {
                "public_key_pem": public_key_pem,
                "audience": "service.example",
            },
        },
    ).json()
    url = f"/api/mettle/sessions/{created['session_id']}"
    issued, state = created["challenges"], created["presence"]

    for suite in ("adversarial", "native"):
        status = presence_client.get(url).json()
        assert status["current_challenge"] == issued
        assert CONTINUITY_CHALLENGE_KEY in status["current_challenge"][suite]
        # Answer from what status returned, as a client without the response must.
        answers = _answers_with_continuity(
            status["current_challenge"], suite, {"q1": {"value": 42}}
        )
        message = submission_signing_bytes(
            session_id=created["session_id"],
            action=f"suite:{suite}",
            nonce=status["presence"]["nonce"],
            previous_transcript_hash=status["presence"]["transcript_hash"],
            payload_hash=answer_hash(answers),
        )
        answered = presence_client.post(
            f"{url}/verify",
            json={
                "suite": suite,
                "answers": answers,
                "presence_proof": {
                    "nonce": status["presence"]["nonce"],
                    "previous_transcript_hash": status["presence"]["transcript_hash"],
                    "signature": _sign(holder_key, message),
                },
            },
        )
        assert answered.status_code == 200, answered.text
        issued, state = answered.json()["next_challenge"], answered.json()["presence"]

    assert state["completed"] is True
    assert presence_client.get(url).json()["current_challenge"] is None


def test_plain_sessions_do_not_repeat_challenges_in_status(
    presence_client: TestClient,  # noqa: F811 - fixture
) -> None:
    created = presence_client.post(
        "/api/mettle/sessions", json={"suites": ["adversarial"]}
    ).json()
    status = presence_client.get(f"/api/mettle/sessions/{created['session_id']}").json()
    assert status["current_challenge"] is None
    assert status["time_budget_ms"] == created["time_budget_ms"]


# ---- Quick sessions ----


def _use_locking_redis(monkeypatch: pytest.MonkeyPatch) -> LockingRedis:
    redis = LockingRedis()
    monkeypatch.setattr(main.settings, "redis_url", "redis://test/0")
    main.app.state.redis = redis
    return redis


@pytest.mark.parametrize("backing", ["memory", "redis"])
def test_quick_status_repeats_the_prompt_without_resetting_its_clock(
    monkeypatch: pytest.MonkeyPatch, backing: str
) -> None:
    if backing == "redis":
        _use_locking_redis(monkeypatch)
    http = TestClient(main.app)
    started = http.post("/api/session/start", json={"difficulty": "basic"}).json()
    session_id = started["session_id"]
    headers = {"X-Session-Token": started["session_token"]}

    status = http.get(f"/api/session/{session_id}", headers=headers).json()
    assert status["current_challenge"] == started["current_challenge"]

    # Throw the next response away and answer from status alone.
    http.post(
        "/api/session/answer",
        json={
            "session_id": session_id,
            "challenge_id": started["current_challenge"]["id"],
            "answer": solve_challenge(started["current_challenge"]),
        },
        headers=headers,
    )
    recovered = http.get(f"/api/session/{session_id}", headers=headers).json()
    prompt = recovered["current_challenge"]
    assert prompt["id"] != started["current_challenge"]["id"]
    assert not {"expected_answer", "chain", "a", "b"} & set(prompt["data"])
    again = http.get(f"/api/session/{session_id}", headers=headers).json()
    assert again["current_challenge"] == prompt

    real_time = time.time
    monkeypatch.setattr(main.time, "time", lambda: real_time() + 100)
    late = http.post(
        "/api/session/answer",
        json={
            "session_id": session_id,
            "challenge_id": prompt["id"],
            "answer": solve_challenge(prompt),
        },
        headers=headers,
    ).json()
    # Two status reads bought no time: the clock ran from the lost response.
    assert late["result"]["response_time_ms"] >= 100_000
    assert late["result"]["passed"] is False


@pytest.mark.asyncio
async def test_without_redis_a_failed_write_never_shows_the_next_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An answer to that prompt would be the one the rollback removed."""

    def fail_slowly(*_args: Any) -> bool:
        time.sleep(0.3)
        return False

    storage = MagicMock()
    storage.save_session.return_value = True
    storage.get_entity_verification_count.return_value = 0
    storage.get_ip_entities.return_value = set()
    storage.update_session_results.side_effect = fail_slowly
    monkeypatch.setattr(main, "db", storage)
    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        started = (await http.post("/api/session/start", json={})).json()
        first = started["current_challenge"]["id"]
        headers = {"X-Session-Token": started["session_token"]}

        async def look() -> str:
            while not storage.update_session_results.called:
                await asyncio.sleep(0.01)
            status = await http.get(
                f"/api/session/{started['session_id']}", headers=headers
            )
            return status.json()["current_challenge"]["id"]

        failed, shown = await asyncio.gather(
            http.post(
                "/api/session/answer",
                json={
                    "session_id": started["session_id"],
                    "challenge_id": first,
                    "answer": "1",
                },
                headers=headers,
            ),
            look(),
        )
    assert failed.status_code == 503
    assert shown == first


@pytest.mark.parametrize("backing", ["memory", "redis"])
def test_batch_sessions_can_be_completed(
    monkeypatch: pytest.MonkeyPatch, backing: str
) -> None:
    if backing == "redis":
        _use_locking_redis(monkeypatch)
    api_key = "recovery-batch-key"  # pragma: allowlist secret
    main.RateTier.register_key(api_key, "pro", "batch-owner")
    http = TestClient(main.app)
    body = http.post(
        "/api/session/batch",
        json={"entity_ids": ["one", "two"], "difficulty": "basic"},
        headers={"X-API-Key": api_key},
    ).json()
    assert body["failed"] == 0
    assert all("error" not in entry for entry in body["sessions"])

    # A caller may open the second session long after the batch was created, and
    # past the few minutes for which a disclosed prompt stays valid.
    real_time = time.time
    offset = 0.0

    class ShiftedDatetime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            return datetime.now(tz) + timedelta(seconds=offset)

    monkeypatch.setattr(main.time, "time", lambda: real_time() + offset)
    monkeypatch.setattr(main, "datetime", ShiftedDatetime)
    monkeypatch.setattr("mettle.verifier.datetime", ShiftedDatetime)
    for index, entry in enumerate(body["sessions"]):
        offset = 600.0 * index
        headers = {"X-Session-Token": entry["session_token"]}
        url = f"/api/session/{entry['session_id']}"
        prompt = http.get(url, headers=headers).json()["current_challenge"]
        assert prompt["id"] == entry["challenge_id"]
        while prompt is not None:
            answered = http.post(
                "/api/session/answer",
                json={
                    "session_id": entry["session_id"],
                    "challenge_id": prompt["id"],
                    "answer": solve_challenge(prompt),
                },
                headers=headers,
            ).json()
            assert answered["result"]["details"]["time_ok"] is True
            prompt = answered["next_challenge"]
        assert http.get(f"{url}/result", headers=headers).json()["verified"] is True


@pytest.mark.parametrize("backing", ["memory", "redis"])
def test_completed_result_is_identical_on_every_read(
    monkeypatch: pytest.MonkeyPatch, backing: str
) -> None:
    if backing == "redis":
        _use_locking_redis(monkeypatch)
    http = TestClient(main.app)
    started = http.post("/api/session/start", json={"difficulty": "basic"}).json()
    session_id = started["session_id"]
    headers = {"X-Session-Token": started["session_token"]}
    prompt = started["current_challenge"]
    while prompt is not None:
        prompt = http.post(
            "/api/session/answer",
            json={
                "session_id": session_id,
                "challenge_id": prompt["id"],
                "answer": solve_challenge(prompt),
            },
            headers=headers,
        ).json()["next_challenge"]

    first = http.get(f"/api/session/{session_id}/result", headers=headers)
    second = http.get(f"/api/session/{session_id}/result", headers=headers)
    assert first.status_code == 200
    assert first.content == second.content
    assert http.get(f"/api/session/{session_id}", headers=headers).json()["result"] == (
        first.json()
    )


def test_quick_storage_work_never_runs_on_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A slow database must not stall other respondents' timers."""
    on_loop: list[str] = []

    def record(name: str, value: Any) -> Any:
        def call(*_args: Any, **_kwargs: Any) -> Any:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return value
            on_loop.append(name)
            return value

        return call

    persistence = MagicMock()
    persistence.save_session.side_effect = record("save_session", True)
    persistence.get_session.side_effect = record("get_session", {"badge_info": None})
    persistence.update_session_results.side_effect = record("update_session", True)
    persistence.save_verification_record.side_effect = record("save_record", True)
    persistence.get_entity_verification_count.side_effect = record("count", 0)
    persistence.get_ip_entities.side_effect = record("ip_entities", set())
    _use_locking_redis(monkeypatch)
    monkeypatch.setattr(main, "db", persistence)

    http = TestClient(main.app)
    started = http.post("/api/session/start", json={"difficulty": "basic"}).json()
    session_id = started["session_id"]
    headers = {"X-Session-Token": started["session_token"]}
    prompt = started["current_challenge"]
    while prompt is not None:
        prompt = http.post(
            "/api/session/answer",
            json={
                "session_id": session_id,
                "challenge_id": prompt["id"],
                "answer": solve_challenge(prompt),
            },
            headers=headers,
        ).json()["next_challenge"]
    http.get(f"/api/session/{session_id}", headers=headers)
    http.get(f"/api/session/{session_id}/result", headers=headers)

    assert persistence.get_session.called
    assert on_loop == []
