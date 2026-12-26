"""End-to-end quick-session decisions with real persistence and lost writes."""

import json
import os
import time
from datetime import datetime, timezone

import httpx
import pytest
import redis.asyncio
from redis.exceptions import ConnectionError as RedisConnectionError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import database
import main
from mettle.legacy_session_store import LegacySessionStore
from mettle.protocol import SUITE_POLICY_VERSION
from mettle.quick_session import elapsed_ms, issue_prompt, restore_terminal
from scripts.testing.solver import solve_challenge
from tests.test_legacy_session_store import FakeRedis, _session_key


@pytest.fixture
async def backing(tmp_path, monkeypatch):
    # The optional integration job provisions its own local-only disposable
    # cluster. Never take service addresses from application configuration.
    root = os.getenv("METTLE_TEST_SOCKET_DIR")
    redis_client: redis.asyncio.Redis | FakeRedis
    if root:
        engine = create_engine(
            "postgresql+psycopg2:///postgres", connect_args={"host": root}
        )
        redis_client = redis.asyncio.from_url(os.environ["METTLE_TEST_REDIS_URL"])
    else:
        engine = create_engine(f"sqlite:///{tmp_path / 'quick.db'}")
        redis_client = FakeRedis()
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "SessionLocal", sessionmaker(bind=engine))
    monkeypatch.setattr(main, "db", database)
    monkeypatch.setattr(main.settings, "redis_url", "redis://test/0")
    main.app.state.redis = redis_client
    try:
        database.init_db()
        yield redis_client
    finally:
        engine.dispose()
        if isinstance(redis_client, redis.asyncio.Redis):
            await redis_client.aclose()


async def _start(http):
    started = (await http.post("/api/session/start", json={})).json()
    http.headers["X-Session-Token"] = started["session_token"]
    return started["session_id"], started["current_challenge"]


def _body(sid, challenge):
    return {
        "session_id": sid,
        "challenge_id": challenge["id"],
        "answer": solve_challenge(challenge),
    }


@pytest.mark.parametrize(
    "recovery", ["answer", "status", "result", "ack", "expiry", "unsigned", "failed"]
)
async def test_terminal_commit_survives_interruption(backing, monkeypatch, recovery):
    # Exercise the original cutoffs without charging the fixture for scheduler
    # pauses. SQL timestamps and Redis key expiry use their real store clocks.
    clock = time.time()
    monkeypatch.setattr(time, "time", lambda: clock)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app), base_url="http://test"
    ) as http:
        monkeypatch.setattr(
            main.settings, "credential_issuance_enabled", recovery != "unsigned"
        )
        sid, prompt = await _start(http)
        for _ in range(2):
            clock += 0.125
            reply = await http.post("/api/session/answer", json=_body(sid, prompt))
            assert reply.json()["result"]["passed"]
            prompt = reply.json()["next_challenge"]
        clock += 0.125
        body = _body(sid, prompt)
        if recovery == "failed":
            body["answer"] = ""
        save = LegacySessionStore.save

        async def interrupt(store, record):
            assert record.session.completed
            if recovery == "ack":
                await save(store, record)
            raise RedisConnectionError("lost final write")

        monkeypatch.setattr(LegacySessionStore, "save", interrupt)
        assert (await http.post("/api/session/answer", json=body)).status_code == 503
        row = database.get_session(sid)
        assert row is not None
        assert row["completed"] and row["completed_at"] is not None
        assert row["challenges"][0]["suite_policy_version"] == SUITE_POLICY_VERSION
        assert bool(row["badge_info"]) == (recovery not in {"unsigned", "failed"})
        monkeypatch.setattr(LegacySessionStore, "save", save)
        monkeypatch.setattr(main.settings, "credential_issuance_enabled", True)
        live = LegacySessionStore(backing)
        url = f"/api/session/{sid}"
        if recovery == "expiry":
            await live.delete(sid)
            assert (await http.get(url)).status_code == 404
            assert (
                await http.post("/api/session/answer", json=body)
            ).status_code == 404
            assert await live.load(sid) is None
            return

        # The retry is outside the grading window but inside the session TTL.
        assert [r["response_time_ms"] for r in row["results"]] == [125] * 3
        clock += 4
        if not isinstance(backing, FakeRedis):
            await backing.pexpire(_session_key(sid), 90_000)
        if recovery == "answer":
            retry = await http.post("/api/session/answer", json=body)
            assert retry.status_code == 200
            assert retry.json()["result"] == row["results"][-1]
        elif recovery == "status":
            assert (await http.get(url)).json()["status"] == "completed"

        result = (await http.get(url + "/result")).json()
        assert result["verified"] is (recovery != "failed")
        assert result["issued_at"] == row["completed_at"].replace(
            tzinfo=timezone.utc
        ).isoformat().replace("+00:00", "Z")
        assert result["results"] == row["results"]
        assert result["badge_info"] == row["badge_info"]
        assert result["credential_eligible"] == bool(row["badge_info"])
        assert (await http.get(url)).json()["result"] == result
        assert (await http.post("/api/session/answer", json=body)).status_code == 404
        assert database.get_session(sid) == row
        if not isinstance(backing, FakeRedis):
            assert 0 < await backing.pttl(_session_key(sid)) <= 90_000
        restored = await live.load(sid)
        assert restored is not None
        session = restored.session
        assert session.completed
        assert session.completed_at == row["completed_at"].replace(tzinfo=timezone.utc)
        assert not database.update_session_results(sid, [], completed=True)
        changed = session.model_copy(deep=True)
        changed.results[-1].passed = not changed.results[-1].passed
        assert not database.update_session_results(sid, changed.results, completed=True)
        assert database.get_session(sid) == row
        for field, invalid in (
            ("access_token_hash", "x"),
            ("results", []),
            ("challenges", []),
        ):
            with pytest.raises(ValueError):
                restore_terminal(session, {**row, field: invalid})


@pytest.mark.parametrize(
    "offset, expected",
    [(399999, 400), (400000, 400), (400001, 401), (401000, 401), (-1, -1)],
)
def test_microsecond_cutoff(offset, expected):
    start = 1_798_000_000.0
    assert elapsed_ms(start, start + offset / 1_000_000) == expected


@pytest.mark.parametrize("ms", [125, 400])
def test_issue_and_receipt_use_the_same_microsecond_precision(ms, monkeypatch):
    session = main.MettleSession(
        session_id="synthetic",
        entity_id=None,
        difficulty=main.Difficulty.BASIC,
        challenges=main.generate_challenge_set(main.Difficulty.BASIC),
        access_token_hash="unused",
    )
    raw = 1_798_000_000.0000014
    monkeypatch.setattr(time, "time", lambda: raw)
    issued = issue_prompt(session)
    assert elapsed_ms(issued, raw + ms / 1000) == ms
    assert elapsed_ms(issued, raw + ms / 1000 + 0.000001) == ms + 1


async def test_clock_excludes_sql_writes_and_grading_waits(backing, monkeypatch):
    clock = time.time()
    monkeypatch.setattr(time, "time", lambda: clock)
    for name in ("save_session", "update_session_results"):
        original = getattr(database, name)

        def slow_write(*args, fn=original, **kwargs):
            nonlocal clock
            clock += 2
            return fn(*args, **kwargs)

        monkeypatch.setattr(database, name, slow_write)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app), base_url="http://test"
    ) as http:
        sid, first = await _start(http)
        assert datetime.fromisoformat(first["issued_at"]).timestamp() == pytest.approx(
            clock, abs=1e-6, rel=0
        )
        clock += 0.125
        original_load = LegacySessionStore.load

        async def slow_load(store, session_id):
            nonlocal clock
            clock += 2
            return await original_load(store, session_id)

        monkeypatch.setattr(LegacySessionStore, "load", slow_load)
        response = (
            await http.post("/api/session/answer", json=_body(sid, first))
        ).json()
        assert response["result"]["response_time_ms"] == 125
        assert response["result"]["passed"]
        next_prompt = response["next_challenge"]
        assert response["remaining_ms"] == next_prompt["time_limit_ms"]
        monkeypatch.setattr(LegacySessionStore, "load", original_load)
        clock += 0.25
        read = (await http.get(f"/api/session/{sid}")).json()
        assert read["current_challenge"] == next_prompt
        assert read["remaining_ms"] == next_prompt["time_limit_ms"] - 250


async def test_legacy_in_flight_policy_requires_restart(monkeypatch):
    client = FakeRedis()
    main.app.state.redis = client
    monkeypatch.setattr(main.settings, "redis_url", "redis://test/0")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app), base_url="http://test"
    ) as http:
        sid, prompt = await _start(http)
        key = _session_key(sid)
        record = json.loads(client.values[key])
        del record["session"]["suite_policy_version"]
        client.values[key] = json.dumps(record)
        reply = await http.post("/api/session/answer", json=_body(sid, prompt))
        assert reply.status_code == 410
        assert reply.json()["code"] == "session_gone"
        assert "policy changed" in reply.json()["detail"]
        assert json.loads(client.values[key]) == record


def test_redis_mode_does_not_preload_local_sessions(monkeypatch):
    from unittest.mock import MagicMock

    db = MagicMock()
    monkeypatch.setattr(main, "db", db)
    monkeypatch.setattr(main.settings, "redis_url", "redis://test/0")
    main._restore_persistent_runtime_state()
    db.get_recent_sessions.assert_not_called()
    db.get_webhooks.assert_called_once()
    db.get_recent_verifications.assert_called_once()


async def test_intermediate_commit_lost_ack_is_never_regraded(backing, monkeypatch):
    original = database.update_session_results

    def lost_ack(*args):
        assert original(*args)
        return False

    monkeypatch.setattr(database, "update_session_results", lost_ack)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app), base_url="http://test"
    ) as http:
        sid, first = await _start(http)
        payload = _body(sid, first)
        reply = await http.post("/api/session/answer", json=payload)
        assert reply.status_code == 200
        payload["answer"] = "different"
        assert (await http.post("/api/session/answer", json=payload)).status_code == 404
        row = database.get_session(sid)
        assert row is not None
        assert row["results"] == [reply.json()["result"]]
        status = (await http.get(f"/api/session/{sid}")).json()
        assert status["results_so_far"] == row["results"]
        assert status["current_challenge"] == reply.json()["next_challenge"]


async def test_historical_terminal_pass_can_be_reconciled_without_new_issuance(
    backing, monkeypatch
):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app), base_url="http://test"
    ) as http:
        sid, prompt = await _start(http)
        for _ in range(2):
            reply = await http.post("/api/session/answer", json=_body(sid, prompt))
            prompt = reply.json()["next_challenge"]
        store = LegacySessionStore(backing)
        before = await store.load(sid)
        assert before is not None
        reply = await http.post("/api/session/answer", json=_body(sid, prompt))
        assert reply.status_code == 200
        before.session.suite_policy_version = None
        await store.save(before)
        with database.get_db() as db:
            row = db.query(database.DBSession).filter_by(session_id=sid).one()
            prompts = json.loads(row.challenges_json)
            for p in prompts:
                del p["suite_policy_version"]
            row.challenges_json = json.dumps(prompts)
            monkeypatch.setattr(main, "SUITE_POLICY_VERSION", "2026-08-14")
            badge = main.generate_signed_badge(None, "basic", 1.0, sid)
            row.badge_info_json = json.dumps({**badge, "signed": True})
            db.commit()
        monkeypatch.setattr(main, "SUITE_POLICY_VERSION", SUITE_POLICY_VERSION)
        result = (await http.get(f"/api/session/{sid}/result")).json()
        assert result["verified"] and result["badge"] == badge["token"]
        assert result["badge_info"]["suite_policy_version"] == "2026-08-14"
