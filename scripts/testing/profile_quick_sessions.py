"""Offline component timings. Run as a module with METTLE_ENVIRONMENT=test.

Uses in-memory SQLite, synthetic prompts and a Redis stand-in. No external
addresses, participant data, authenticated issuance or production thresholds.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import tracemalloc
from collections import defaultdict
from contextlib import contextmanager
from typing import Iterator
from unittest.mock import patch

from sqlalchemy import create_engine, insert
from sqlalchemy.orm import sessionmaker

import database
import main
from mettle.legacy_session_store import LegacySessionRecord, LegacySessionStore
from mettle.models import Difficulty, MettleSession
from mettle.protocol import SUITE_POLICY_VERSION
from mettle.quick_session import apply_answer, elapsed_ms, issue_prompt
from tests.test_legacy_session_store import FakeRedis


def startup() -> list[dict[str, int | float]]:
    """Measure the restoration stage only, excluding preparation of the fixture."""
    output = []
    prompts = json.dumps(
        [
            c.model_dump(mode="json")
            for c in main.generate_challenge_set(Difficulty.BASIC)
        ]
    )
    previous = 0
    for n in (0, 1000, 5000):
        if n:
            with database.engine.begin() as conn:
                conn.execute(
                    insert(database.DBSession),
                    [
                        dict(
                            session_id=f"synthetic-{i}",
                            difficulty="basic",
                            challenges_json=prompts,
                            access_token_hash="0" * 64,
                        )
                        for i in range(previous, n)
                    ],
                )
        previous = n
        with patch.object(
            database, "get_recent_sessions", wraps=database.get_recent_sessions
        ) as preload:
            tracemalloc.start()
            start = time.perf_counter()
            try:
                main._restore_persistent_runtime_state()
                duration = (time.perf_counter() - start) * 1000
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            preload.assert_not_called()
            output.append(
                dict(recent=n, elapsed_ms=round(duration, 3), peak_python_bytes=peak)
            )
    return output


async def profile(difficulty: Difficulty, samples: int, delay_ms: float) -> dict:
    timings: dict[str, list[float]] = defaultdict(list)

    @contextmanager
    def measure(name: str) -> Iterator[None]:
        start = time.perf_counter()
        yield
        timings[name].append((time.perf_counter() - start) * 1000)

    for i in range(samples):
        store = LegacySessionStore(FakeRedis())
        with measure("generate"):
            session = MettleSession(
                session_id=f"profile-{difficulty.value}-{i}",
                suite_policy_version=SUITE_POLICY_VERSION,
                entity_id=None,
                difficulty=difficulty,
                challenges=main.generate_challenge_set(difficulty),
                access_token_hash="0" * 64,
            )
        with measure("initial_persistence"):
            await store.create(LegacySessionRecord(session, None))
            if not main._persist_new_legacy_session(session):
                raise RuntimeError("Unable to store fixture")
        while not session.completed:
            with measure("issue_to_dispatch"):
                issued = issue_prompt(session)
                await store.save(LegacySessionRecord(session, issued))
            with measure("dispatch_to_receipt"):
                if delay_ms:
                    time.sleep(delay_ms / 1000)
                received = time.time()
            async with store.mutation(session.session_id):
                with measure("post_receipt_storage"):
                    if delay_ms:
                        time.sleep(delay_ms / 1000)
                    live = await store.load(session.session_id)
                    if live is None or live.issued_at != issued:
                        raise RuntimeError("Missing prompt clock")
                    session = live.session
                if len(session.results) == len(session.challenges) - 1:
                    with measure("terminal_lookup"):
                        if main._restore_committed_result(session):
                            raise RuntimeError("Unexpected terminal verdict")
                with measure("grade"):
                    transition = apply_answer(session, "", issued, received)
                    if transition.result.response_time_ms != elapsed_ms(
                        issued, received
                    ):
                        raise RuntimeError("Grading wait changed response time")
                with measure(
                    "terminal_commit" if session.completed else "progress_commit"
                ):
                    if not session.completed:
                        await store.save(LegacySessionRecord(session, None))
                    main._commit_progress(session)
                    if session.completed:
                        await store.save(LegacySessionRecord(session, None))
    return {
        name: {
            "samples": len(values),
            **{
                f"p{p}_ms": round(
                    sorted(values)[math.ceil(p * len(values) / 100) - 1], 4
                )
                for p in (50, 95, 99)
            },
        }
        for name, values in timings.items()
    }


async def run(samples: int, delay_ms: float) -> dict:
    if os.getenv("METTLE_ENVIRONMENT") != "test":
        raise SystemExit("Set METTLE_ENVIRONMENT=test for this isolated profile")
    engine = create_engine("sqlite://")
    try:
        with (
            patch.object(database, "engine", engine),
            patch.object(database, "SessionLocal", sessionmaker(bind=engine)),
            patch.object(main, "db", database),
            patch.object(main.settings, "redis_url", "redis://test/0"),
        ):
            database.init_db()
            return {
                "mode": "synthetic, in-memory SQLite and simulated Redis",
                "injected_delay_per_phase_ms": delay_ms,
                "redis_mode_restore": startup(),
                "basic": await profile(Difficulty.BASIC, samples, delay_ms),
                "full": await profile(Difficulty.FULL, samples, delay_ms),
            }
    finally:
        engine.dispose()


if __name__ == "__main__":
    import asyncio

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--delay-ms", type=float, default=1.0)
    args = parser.parse_args()
    if not 1 <= args.samples <= 1000 or not 0 <= args.delay_ms <= 100:
        parser.error("use 1 to 1000 samples and a delay between 0 and 100 ms")
    print(json.dumps(asyncio.run(run(args.samples, args.delay_ms)), indent=2))
