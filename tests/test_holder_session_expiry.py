"""Abandoned holder sessions leave the active budget instead of holding it forever."""

from __future__ import annotations

import time

import pytest

import mettle.holder as holder_module
from mettle.holder import HOLDER_SESSION_TTL_SECONDS, HolderPolicyError
from tests import test_holder_policy as policy_tests
from tests.test_holder_policy import ISSUER, _holder, _presence

issuer_key = policy_tests.issuer_key  # re-registers the shared pytest fixture

SUBMISSION = {
    "action": "suite:adversarial",
    "nonce": "n" * 32,
    "previous_transcript_hash": "sha256:" + "a" * 64,
    "payload_hash": "sha256:" + "b" * 64,
}


def _authorize(holder, session_id: str) -> None:
    holder.authorize_session(
        issuer=ISSUER,
        session_id=session_id,
        presence=_presence(holder, session_id=session_id),
    )


def _advance(monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:
    later = time.time() + seconds
    monkeypatch.setattr(holder_module.time, "time", lambda: later)


def test_abandoned_session_frees_the_active_budget(
    issuer_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    holder, _ = _holder(issuer_key, max_active_sessions=1)
    _authorize(holder, "abandoned")
    with pytest.raises(HolderPolicyError, match="Active-session budget"):
        _authorize(holder, "blocked")
    _advance(monkeypatch, HOLDER_SESSION_TTL_SECONDS + 1)
    _authorize(holder, "next")
    assert holder.status()["active_sessions"] == 1
    # The expired record is kept, so its session ID still cannot be re-authorized.
    with pytest.raises(HolderPolicyError, match="already been authorized"):
        _authorize(holder, "abandoned")


def test_pending_session_expires_and_is_never_signed_again(
    issuer_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    holder, _ = _holder(issuer_key, max_active_sessions=1)
    _authorize(holder, "stalled")
    holder.reserve_submission(session_id="stalled", **SUBMISSION)
    with pytest.raises(HolderPolicyError, match="different submission"):
        holder.reserve_submission(
            session_id="stalled",
            **{**SUBMISSION, "payload_hash": "sha256:" + "c" * 64},
        )
    _advance(monkeypatch, HOLDER_SESSION_TTL_SECONDS + 1)
    with pytest.raises(HolderPolicyError, match="expired"):
        holder.sign_submission(session_id="stalled", **SUBMISSION)
    _authorize(holder, "after-stall")
    assert holder.status()["active_sessions"] == 1


def test_snapshot_round_trip_keeps_authorization_time(
    issuer_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    holder, signer = _holder(issuer_key)
    _authorize(holder, "persisted")
    snapshot = holder.export_state()
    restored = holder_module.PresenceHolder(signer, holder._policy)
    restored.restore_state(snapshot)
    _advance(monkeypatch, HOLDER_SESSION_TTL_SECONDS + 1)
    assert restored.status()["active_sessions"] == 0


def test_legacy_snapshot_without_authorization_time_restores_and_later_expires(
    issuer_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    holder, signer = _holder(issuer_key)
    _authorize(holder, "legacy")
    snapshot = holder.export_state()
    for session in snapshot["sessions"]:
        session.pop("authorized_at", None)
    restored = holder_module.PresenceHolder(signer, holder._policy)
    restored.restore_state(snapshot)
    assert restored.status()["active_sessions"] == 1
    _advance(monkeypatch, HOLDER_SESSION_TTL_SECONDS + 1)
    assert restored.status()["active_sessions"] == 0
