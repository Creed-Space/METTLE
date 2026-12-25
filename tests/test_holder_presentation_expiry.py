"""Unsigned presentation reservations for expired challenges stop consuming budget."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from mettle.holder import (
    EphemeralEd25519Signer,
    HolderPolicy,
    HolderPolicyError,
    PresenceHolder,
    _Credential,
)
from mettle.presence import presentation_signing_bytes

ISSUER = "https://mettle.example"
AUDIENCE = "service.example"
JTI = "c" * 32


def _holder(*, per_credential: int = 1, records: int = 100000) -> PresenceHolder:
    holder = PresenceHolder(
        EphemeralEd25519Signer(),
        HolderPolicy(
            issuer_public_keys={ISSUER: EphemeralEd25519Signer().public_key_pem},
            allowed_audiences=frozenset({AUDIENCE}),
            max_presentations_per_credential=per_credential,
            max_presentation_records=records,
        ),
    )
    holder._credentials[JTI] = _Credential(
        issuer=ISSUER,
        session_id="session",
        credential_jti=JTI,
        audience=AUDIENCE,
        transcript_hash="sha256:" + "a" * 64,
        sequence=1,
    )
    return holder


def _stale_reservation(holder: PresenceHolder, challenge_id: str, signature=None):
    expired = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
    message = presentation_signing_bytes(
        challenge_id=challenge_id,
        nonce="p" * 32,
        audience=AUDIENCE,
        credential_jti=JTI,
        expires_at=expired,
    )
    holder._credentials[JTI].presentations[challenge_id] = (message, signature)
    holder._presentation_ids[challenge_id] = (message, signature)


def _reserve(holder: PresenceHolder, challenge_id: str) -> bytes:
    return holder.reserve_presentation(
        challenge_id=challenge_id,
        nonce="q" * 32,
        audience=AUDIENCE,
        credential_jti=JTI,
        expires_at=(datetime.now(timezone.utc) + timedelta(seconds=60)).isoformat(),
    )


def test_expired_unsigned_reservation_frees_the_credential_budget() -> None:
    holder = _holder(per_credential=1)
    _stale_reservation(holder, "stale")
    _reserve(holder, "fresh")
    assert set(holder._credentials[JTI].presentations) == {"fresh"}
    assert set(holder._presentation_ids) == {"fresh"}


def test_expired_unsigned_reservation_frees_the_global_record_budget() -> None:
    holder = _holder(per_credential=8, records=1)
    _stale_reservation(holder, "stale")
    _reserve(holder, "fresh")
    assert set(holder._presentation_ids) == {"fresh"}


def test_signed_presentation_still_counts_after_expiry() -> None:
    holder = _holder(per_credential=1)
    _stale_reservation(holder, "signed", signature="A" * 88)
    with pytest.raises(HolderPolicyError, match="budget"):
        _reserve(holder, "fresh")
    assert "signed" in holder._presentation_ids


def test_live_unsigned_reservation_still_counts() -> None:
    holder = _holder(per_credential=1)
    _reserve(holder, "pending")
    with pytest.raises(HolderPolicyError, match="budget"):
        _reserve(holder, "second")
