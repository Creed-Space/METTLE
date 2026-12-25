"""Webhook registrations survive storage faults and key rotation safely."""

from __future__ import annotations

import threading
import time
from collections.abc import Generator
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import database
import main

_HOOK = "https://hooks.example.com/mettle"
_ADMIN = {"X-Admin-Key": "test-admin-key-for-mettle-testing-only"}


@pytest.fixture(autouse=True)
def no_leftover_webhooks() -> Generator[None]:
    main.webhooks.clear()
    yield
    main.webhooks.clear()


@pytest.fixture
def store(tmp_path: Path) -> Generator[ModuleType]:
    engine = create_engine(f"sqlite:///{tmp_path / 'webhooks.db'}")
    with (
        patch.object(database, "engine", engine),
        patch.object(database, "SessionLocal", sessionmaker(bind=engine)),
    ):
        database.init_db()
        yield database
    engine.dispose()


def test_failed_update_keeps_the_existing_registration() -> None:
    main.WebhookManager.register("owner", _HOOK)
    unavailable = MagicMock()
    unavailable.save_webhook.return_value = False
    with patch.object(main, "db", unavailable):
        with pytest.raises(RuntimeError, match="unavailable"):
            main.WebhookManager.register("owner", "https://new.example.com/hook")
    assert main.webhooks["owner"]["url"] == _HOOK


def test_replacing_a_registration_never_evicts_another(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(main, "MAX_WEBHOOKS", 2)
    main.WebhookManager.register("first", _HOOK)
    main.WebhookManager.register("second", _HOOK)
    main.WebhookManager.register("second", "https://new.example.com/hook")
    assert set(main.webhooks) == {"first", "second"}


def test_a_failed_removal_is_reported_and_changes_nothing() -> None:
    main.WebhookManager.register("owner", _HOOK)
    unavailable = MagicMock()
    unavailable.delete_webhook.side_effect = RuntimeError("storage down")
    with patch.object(main, "db", unavailable):
        response = TestClient(main.app).delete("/api/webhooks/owner", headers=_ADMIN)
    assert response.status_code == 503
    assert response.json()["code"] == "dependency_unavailable"
    assert "owner" in main.webhooks


def test_a_removal_waits_for_a_registration_already_under_way() -> None:
    """Otherwise the database forgets the webhook while this process keeps it."""
    stored: set[str] = set()
    saving = threading.Event()

    def save(entity_id: str, *_details: object) -> bool:
        stored.add(entity_id)
        saving.set()
        time.sleep(0.3)
        return True

    def delete(entity_id: str, *, raise_on_error: bool) -> bool:
        assert raise_on_error
        existed = entity_id in stored
        stored.discard(entity_id)
        return existed

    storage = MagicMock()
    storage.save_webhook.side_effect = save
    storage.delete_webhook.side_effect = delete
    with patch.object(main, "db", storage):
        registration = threading.Thread(
            target=main.WebhookManager.register, args=("owner", _HOOK)
        )
        registration.start()
        assert saving.wait(30)
        assert main.WebhookManager.unregister("owner") is True
        registration.join()
    assert stored == set()
    assert "owner" not in main.webhooks


def test_storage_error_is_distinct_from_nothing_to_delete(store: ModuleType) -> None:
    assert store.delete_webhook("nobody", raise_on_error=True) is False
    with patch.object(store, "SessionLocal", side_effect=OSError("down")):
        assert store.delete_webhook("nobody") is False
        with pytest.raises(RuntimeError, match="persistence unavailable"):
            store.delete_webhook("nobody", raise_on_error=True)


def test_rotated_key_disables_only_the_webhooks_it_sealed(
    store: ModuleType, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    sealed_value = "s" * 40
    monkeypatch.setenv("METTLE_SECRET_KEY", "first-key-first-key-first-key-1234")
    assert store.save_webhook("sealed", _HOOK, ["badge.issued"], sealed_value)
    assert store.save_webhook("unsigned", _HOOK, ["badge.issued"], None)

    monkeypatch.setenv("METTLE_SECRET_KEY", "other-key-other-key-other-key-1234")
    recovered = store.get_webhooks(raise_on_error=True)

    assert [row["entity_id"] for row in recovered] == ["unsigned"]
    assert "sealed" in caplog.text and sealed_value not in caplog.text
    # Nothing was deleted: the old key still opens it.
    monkeypatch.setenv("METTLE_SECRET_KEY", "first-key-first-key-first-key-1234")
    assert len(store.get_webhooks(raise_on_error=True)) == 2


def test_service_starts_after_the_secret_key_changes(
    store: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("METTLE_SECRET_KEY", "first-key-first-key-first-key-1234")
    assert store.save_webhook("sealed", _HOOK, ["badge.issued"], "s" * 40)
    monkeypatch.setenv("METTLE_SECRET_KEY", "other-key-other-key-other-key-1234")
    monkeypatch.setattr(main, "db", store)

    main._restore_persistent_runtime_state()

    # Never delivered unsigned, and never fatal.
    assert "sealed" not in main.webhooks


def test_real_storage_failure_still_stops_recovery(store: ModuleType) -> None:
    with patch.object(store, "SessionLocal", side_effect=OSError("down")):
        with pytest.raises(RuntimeError, match="recovery unavailable"):
            store.get_webhooks(raise_on_error=True)


def test_first_completion_time_is_kept(store: ModuleType) -> None:
    assert store.save_session("ses_x", None, "basic", [], "a" * 64)
    assert store.update_session_results("ses_x", [], completed=True)
    first = store.get_recent_sessions()[0]["completed_at"]
    assert store.update_session_results("ses_x", [], completed=True)
    assert first is not None
    assert store.get_recent_sessions()[0]["completed_at"] == first
