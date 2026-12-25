"""Ed25519+ML-DSA-65 hybrid issuer keys (F096) and Presence protocol v2 (F097)."""

from __future__ import annotations

import base64
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)
from fastapi.testclient import TestClient

import mettle.signing as issuer_signing
from mettle.holder import EphemeralHybridSigner, HolderPolicy, PresenceHolder
from mettle.pq import (
    HYBRID_ALGORITHM,
    HYBRID_SIGNATURE_LEN,
    HybridPrivateKey,
    encode_hybrid_public_key,
    verify_hybrid,
)
from mettle.presence import (
    PRESENCE_PROTOCOL,
    PRESENCE_PROTOCOL_V2,
    answer_hash,
    key_fingerprint,
    key_protocol,
    presence_state_signing_bytes,
    presentation_signing_bytes,
    submission_signing_bytes,
    validate_public_key,
)
from mettle.vcp import (
    build_credential_status_receipt,
    build_mettle_attestation,
    verify_credential_status_receipt,
    verify_mettle_attestation_with_keyring,
)
from tests import test_presence_protocol as presence_tests
from tests.test_presence_protocol import BRONZE_SUITES, _answers_with_continuity

pytest.importorskip("cryptography.hazmat.primitives.asymmetric.mldsa")

# Reuse the Presence router harness: the in-memory app client and the autouse
# dev-mode issuer key.
client = presence_tests.client
signing_state = presence_tests.signing_state

ROOT = Path(__file__).resolve().parents[1]
VECTORS = json.loads(
    (ROOT / "fixtures" / "pq" / "hybrid_sig_vectors.json").read_text(encoding="utf-8")
)
WHEN = datetime(2030, 1, 1, 12, 0, tzinfo=timezone.utc)
ED_SEED = bytes(range(32))
ML_SEED = bytes(range(32, 64))


def _private_pem(key: Ed25519PrivateKey) -> str:
    return key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()).decode(
        "ascii"
    )


def _public_pem(key: Ed25519PrivateKey) -> str:
    return (
        key.public_key()
        .public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)
        .decode("ascii")
    )


def _reset_signing() -> None:
    issuer_signing._private_key = None
    issuer_signing._public_key = None
    issuer_signing._hybrid_private_key = None
    issuer_signing._ed25519_key_id = None
    issuer_signing._initialized = False
    issuer_signing._keyring_cache_key = None
    issuer_signing._keyring_cache_value = None


def _isolate_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the environment, not a local .env, the only key source."""
    monkeypatch.setattr(
        "mettle.app_config.settings",
        type("MockSettings", (), {"vcp_signing_key": "", "dev_mode": False})(),
    )


@pytest.fixture()
def hybrid_issuer(monkeypatch: pytest.MonkeyPatch):
    ed_key = Ed25519PrivateKey.from_private_bytes(ED_SEED)
    monkeypatch.setenv("METTLE_VCP_SIGNING_KEY", _private_pem(ed_key))
    monkeypatch.setenv("METTLE_VCP_SIGNING_KEY_ID", "issuer-ed25519")
    monkeypatch.setenv("METTLE_VCP_MLDSA_SIGNING_SEED", ML_SEED.hex())
    monkeypatch.setenv("METTLE_VCP_HYBRID_SIGNING_KEY_ID", "issuer-hybrid")
    monkeypatch.delenv("METTLE_VCP_VERIFYING_KEYS", raising=False)
    monkeypatch.delenv("METTLE_VCP_REQUIRE_PQ", raising=False)
    _isolate_settings(monkeypatch)
    _reset_signing()
    assert issuer_signing.init_signing() is True
    yield ed_key
    _reset_signing()


def _attestation(key_id: str) -> dict[str, Any]:
    return build_mettle_attestation(
        session_id="pq-session",
        difficulty="standard",
        suites_passed=list(BRONZE_SUITES),
        suites_failed=[],
        pass_rate=1.0,
        subject_id="subject",
        key_id=key_id,
        reviewed_at=datetime.now(timezone.utc),
    )


# ---- shared vectors -------------------------------------------------------


def test_vector_constants() -> None:
    assert VECTORS["alg_id"] == HYBRID_ALGORITHM
    assert VECTORS["prefix_id"] == "ed25519+mldsa65"
    assert VECTORS["mldsa_context"] == ""
    assert VECTORS["sig_len"] == HYBRID_SIGNATURE_LEN


@pytest.mark.parametrize("vector", VECTORS["vectors"] + VECTORS["negative"])
def test_shared_vectors(vector: dict[str, Any]) -> None:
    public_key = bytes.fromhex(vector["public_key_hex"])
    message = bytes.fromhex(vector["message_hex"])
    signature = bytes.fromhex(vector["signature_hex"])
    assert verify_hybrid(public_key, message, signature) is vector["valid"]
    if len(public_key) == 1984:
        tagged = encode_hybrid_public_key(public_key)
        assert (
            issuer_signing.verify_signature(
                tagged, message, base64.b64encode(signature).decode("ascii")
            )
            is vector["valid"]
        )
    if "ed25519_seed_hex" in vector:
        derived = HybridPrivateKey(
            Ed25519PrivateKey.from_private_bytes(
                bytes.fromhex(vector["ed25519_seed_hex"])
            ),
            bytes.fromhex(vector["mldsa65_seed_hex"]),
        ).public_key_bytes()
        assert derived.hex() == vector["public_key_hex"]


# ---- F096: hybrid issuer --------------------------------------------------


def test_hybrid_issuer_publishes_algorithm_per_key(hybrid_issuer) -> None:
    info = issuer_signing.get_public_key_info()
    assert info["key_id"] == "issuer-hybrid"
    assert info["algorithm"] == HYBRID_ALGORITHM
    assert info["public_key"].startswith("ed25519+mldsa65:")
    assert info["public_key_pem"] is None
    entries = {entry["key_id"]: entry for entry in info["keys"]}
    assert entries["issuer-hybrid"]["algorithm"] == HYBRID_ALGORITHM
    assert entries["issuer-hybrid"]["status"] == "active"
    assert entries["issuer-ed25519"] == {
        "key_id": "issuer-ed25519",
        "algorithm": "Ed25519",
        "public_key_pem": _public_pem(hybrid_issuer),
        "status": "verify-only",
    }


def test_hybrid_credential_and_status_receipt_verify(hybrid_issuer) -> None:
    keyring = issuer_signing.get_public_keyring()
    attestation = _attestation("issuer-hybrid")
    assert attestation["credential_issued"] is True
    assert attestation["signature"].startswith("ed25519+mldsa65:")
    raw = base64.b64decode(attestation["signature"].split(":", 1)[1])
    assert len(raw) == HYBRID_SIGNATURE_LEN
    assert verify_mettle_attestation_with_keyring(attestation, keyring) is True

    receipt = build_credential_status_receipt(
        attestation["metadata"]["jti"], revoked=False, key_id="issuer-hybrid"
    )
    assert verify_credential_status_receipt(
        receipt, keyring, credential_jti=attestation["metadata"]["jti"]
    )


def test_hybrid_anchor_rejects_ed25519_only_and_mismatched_signatures(
    hybrid_issuer,
) -> None:
    keyring = issuer_signing.get_public_keyring()
    attestation = _attestation("issuer-hybrid")
    raw = base64.b64decode(attestation["signature"].split(":", 1)[1])
    # Ed25519 half alone, under either tag, is rejected by the hybrid anchor.
    for tag in ("ed25519", "ed25519+mldsa65"):
        forged = dict(attestation)
        forged["signature"] = f"{tag}:" + base64.b64encode(raw[:64]).decode()
        assert verify_mettle_attestation_with_keyring(forged, keyring) is False
    # A tampered ML-DSA half fails even though the Ed25519 half is intact.
    tampered = bytearray(raw)
    tampered[100] ^= 1
    forged = dict(attestation)
    forged["signature"] = "ed25519+mldsa65:" + base64.b64encode(tampered).decode()
    assert verify_mettle_attestation_with_keyring(forged, keyring) is False
    # A hybrid signature presented under the Ed25519 key ID is rejected.
    forged = dict(attestation)
    forged["auditor_key_id"] = "issuer-ed25519"
    assert verify_mettle_attestation_with_keyring(forged, keyring) is False


def test_ed25519_credentials_keep_verifying_and_require_pq_refuses_them(
    hybrid_issuer, monkeypatch: pytest.MonkeyPatch
) -> None:
    keyring = issuer_signing.get_public_keyring()
    # A credential the Ed25519 key signed before the hybrid key was enabled.
    saved = issuer_signing._hybrid_private_key
    issuer_signing._hybrid_private_key = None
    legacy = _attestation("issuer-ed25519")
    issuer_signing._hybrid_private_key = saved
    assert legacy["signature"].startswith("ed25519:")
    assert verify_mettle_attestation_with_keyring(legacy, keyring) is True
    monkeypatch.setenv("METTLE_VCP_REQUIRE_PQ", "true")
    assert verify_mettle_attestation_with_keyring(legacy, keyring) is False
    assert (
        verify_mettle_attestation_with_keyring(_attestation("issuer-hybrid"), keyring)
        is True
    )


@pytest.mark.parametrize(
    ("value", "required"),
    [
        *((value, True) for value in ("1", "true", "T", "yes", "y", " ON ")),
        *((value, False) for value in ("0", "false", "F", "no", "n", "off")),
        # A typing slip must not quietly accept the weaker signatures.
        ("ture", True),
        ("required", True),
    ],
)
def test_require_pq_reads_every_boolean_the_settings_accept(
    monkeypatch: pytest.MonkeyPatch, value: str, required: bool
) -> None:
    monkeypatch.setenv("METTLE_VCP_REQUIRE_PQ", value)
    assert issuer_signing.require_pq_enabled() is required


def test_unreadable_settings_do_not_accept_the_weaker_signatures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The operator may have required post-quantum keys there."""
    monkeypatch.delenv("METTLE_VCP_REQUIRE_PQ", raising=False)
    monkeypatch.setitem(sys.modules, "mettle.app_config", None)
    assert issuer_signing.require_pq_enabled() is True


def test_the_packaged_cli_accepts_ordinary_credentials_without_server_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`mettle-verifier` does not install pydantic-settings, so has nothing to read."""
    monkeypatch.delenv("METTLE_VCP_REQUIRE_PQ", raising=False)
    monkeypatch.delitem(sys.modules, "mettle.app_config")
    monkeypatch.setitem(sys.modules, "pydantic_settings", None)
    assert issuer_signing.require_pq_enabled() is False
    monkeypatch.setenv("METTLE_VCP_REQUIRE_PQ", "true")
    assert issuer_signing.require_pq_enabled() is True


def test_hybrid_key_id_must_differ_and_seed_must_be_valid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "METTLE_VCP_SIGNING_KEY", _private_pem(Ed25519PrivateKey.generate())
    )
    monkeypatch.setenv("METTLE_VCP_SIGNING_KEY_ID", "same-id")
    monkeypatch.setenv("METTLE_VCP_MLDSA_SIGNING_SEED", ML_SEED.hex())
    monkeypatch.setenv("METTLE_VCP_HYBRID_SIGNING_KEY_ID", "same-id")
    _isolate_settings(monkeypatch)
    _reset_signing()
    try:
        assert issuer_signing.init_signing() is False
        assert issuer_signing.is_available() is False
        monkeypatch.setenv("METTLE_VCP_HYBRID_SIGNING_KEY_ID", "other-id")
        monkeypatch.setenv("METTLE_VCP_MLDSA_SIGNING_SEED", "zz" * 32)
        _reset_signing()
        assert issuer_signing.init_signing() is False
    finally:
        _reset_signing()


def test_verifying_keyring_accepts_tagged_hybrid_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retired = HybridPrivateKey(Ed25519PrivateKey.generate(), b"\x05" * 32)
    monkeypatch.setenv("METTLE_DEV_MODE", "true")
    monkeypatch.delenv("METTLE_VCP_SIGNING_KEY", raising=False)
    monkeypatch.delenv("METTLE_VCP_MLDSA_SIGNING_SEED", raising=False)
    monkeypatch.setenv(
        "METTLE_VCP_VERIFYING_KEYS",
        json.dumps({"retired-hybrid": retired.public_key_tagged()}),
    )
    _isolate_settings(monkeypatch)
    _reset_signing()
    try:
        assert issuer_signing.init_signing() is True
        info = issuer_signing.get_public_key_info()
        assert info["algorithm"] == "Ed25519"
        entries = {entry["key_id"]: entry for entry in info["keys"]}
        assert entries["retired-hybrid"]["algorithm"] == HYBRID_ALGORITHM
        assert entries["retired-hybrid"]["public_key"] == retired.public_key_tagged()
        monkeypatch.setenv(
            "METTLE_VCP_VERIFYING_KEYS",
            json.dumps({"bad": "ed25519+mldsa65:AAAA"}),
        )
        with pytest.raises(RuntimeError, match="not a valid"):
            issuer_signing.get_public_keyring()
    finally:
        _reset_signing()


# ---- F097: Presence protocol v2 -------------------------------------------


def test_presence_v1_bytes_are_unchanged_and_v2_is_key_selected() -> None:
    v1 = submission_signing_bytes(
        session_id="s",
        action="suite:adversarial",
        nonce="n" * 32,
        previous_transcript_hash="sha256:" + "a" * 64,
        payload_hash="sha256:" + "b" * 64,
    )
    assert json.loads(v1)["protocol"] == PRESENCE_PROTOCOL
    v2 = submission_signing_bytes(
        session_id="s",
        action="suite:adversarial",
        nonce="n" * 32,
        previous_transcript_hash="sha256:" + "a" * 64,
        payload_hash="sha256:" + "b" * 64,
        protocol=PRESENCE_PROTOCOL_V2,
    )
    assert v1.replace(b"presence-v1", b"presence-v2") == v2
    with pytest.raises(ValueError, match="unsupported"):
        submission_signing_bytes(
            session_id="s",
            action="suite:adversarial",
            nonce="n" * 32,
            previous_transcript_hash="sha256:" + "a" * 64,
            payload_hash="sha256:" + "b" * 64,
            protocol="mettle-presence-v9",
        )
    hybrid = EphemeralHybridSigner(mldsa65_seed=b"\x01" * 32).public_key_pem
    assert key_protocol(hybrid) == PRESENCE_PROTOCOL_V2
    assert validate_public_key(hybrid) == hybrid
    assert key_fingerprint(hybrid).startswith("sha256:")
    assert key_protocol(_public_pem(Ed25519PrivateKey.generate())) == PRESENCE_PROTOCOL


def _sign(signer: HybridPrivateKey, message: bytes) -> str:
    return base64.b64encode(signer.sign(message)).decode("ascii")


def test_presence_v2_session_and_presentation_end_to_end(client: TestClient) -> None:
    holder = HybridPrivateKey(Ed25519PrivateKey.generate(), b"\x09" * 32)
    created = client.post(
        "/api/mettle/sessions",
        json={
            "suites": BRONZE_SUITES,
            "difficulty": "standard",
            "presence": {
                "public_key_pem": holder.public_key_tagged(),
                "audience": "service.example",
            },
        },
    )
    assert created.status_code == 201, created.text
    creation = created.json()
    session_id = creation["session_id"]
    state = creation["presence"]
    assert state["protocol"] == PRESENCE_PROTOCOL_V2
    issued = creation["challenges"]

    # An Ed25519-only signature (64 bytes) is refused on a v2 session.
    first = _answers_with_continuity(issued, BRONZE_SUITES[0], {"q1": {"value": 42}})
    v2_message = submission_signing_bytes(
        session_id=session_id,
        action=f"suite:{BRONZE_SUITES[0]}",
        nonce=state["nonce"],
        previous_transcript_hash=state["transcript_hash"],
        payload_hash=answer_hash(first),
        protocol=PRESENCE_PROTOCOL_V2,
    )
    half = client.post(
        f"/api/mettle/sessions/{session_id}/verify",
        json={
            "suite": BRONZE_SUITES[0],
            "answers": first,
            "presence_proof": {
                "nonce": state["nonce"],
                "previous_transcript_hash": state["transcript_hash"],
                "signature": base64.b64encode(holder.sign(v2_message)[:64]).decode(),
            },
        },
    )
    assert half.status_code == 400, half.text

    for index, suite in enumerate(BRONZE_SUITES):
        answers = _answers_with_continuity(issued, suite, {"q1": {"value": 42}})
        message = submission_signing_bytes(
            session_id=session_id,
            action=f"suite:{suite}",
            nonce=state["nonce"],
            previous_transcript_hash=state["transcript_hash"],
            payload_hash=answer_hash(answers),
            protocol=PRESENCE_PROTOCOL_V2,
        )
        response = client.post(
            f"/api/mettle/sessions/{session_id}/verify",
            json={
                "suite": suite,
                "answers": answers,
                "presence_proof": {
                    "nonce": state["nonce"],
                    "previous_transcript_hash": state["transcript_hash"],
                    "signature": _sign(holder, message),
                },
            },
        )
        assert response.status_code == 200, response.text
        body = response.json()
        state = body["presence"]
        assert state["protocol"] == PRESENCE_PROTOCOL_V2
        if index + 1 < len(BRONZE_SUITES):
            issued = body["next_challenge"]

    result = client.get(f"/api/mettle/sessions/{session_id}/result?include_vcp=true")
    assert result.status_code == 200, result.text
    attestation = result.json()["vcp_attestation"]
    proof = attestation["metadata"]["proof_of_possession"]
    assert proof["protocol"] == PRESENCE_PROTOCOL_V2
    assert proof["public_key_pem"] == holder.public_key_tagged()

    challenge = client.post(
        "/api/mettle/presentation-challenges",
        json={
            "credential_jti": attestation["metadata"]["jti"],
            "audience": "service.example",
        },
    ).json()
    message = presentation_signing_bytes(
        challenge_id=challenge["challenge_id"],
        nonce=challenge["nonce"],
        audience=challenge["audience"],
        credential_jti=attestation["metadata"]["jti"],
        expires_at=challenge["expires_at"],
        protocol=PRESENCE_PROTOCOL_V2,
    )
    valid = client.post(
        "/api/mettle/presentations/verify",
        json={
            "challenge_id": challenge["challenge_id"],
            "attestation": attestation,
            "holder_signature": _sign(holder, message),
        },
    )
    assert valid.status_code == 200, valid.text
    assert valid.json()["valid"] is True


def test_v2_proof_cannot_be_relabelled_as_v1() -> None:
    holder = EphemeralHybridSigner(mldsa65_seed=b"\x02" * 32)
    state = {
        "protocol": PRESENCE_PROTOCOL,
        "public_key_pem": holder.public_key_pem,
        "key_fingerprint": key_fingerprint(holder.public_key_pem),
        "audience": "a",
        "credential_jti": "a" * 32,
        "transcript_hash": "sha256:" + "a" * 64,
        "sequence": 1,
        "started_at_unix_ms": 1,
        "submissions": [
            {
                "sequence": 1,
                "action": "suite:adversarial",
                "response_time_ms": 1,
                "accepted_at_unix_ms": 2,
                "transcript_hash": "sha256:" + "a" * 64,
            }
        ],
    }
    from mettle.presence import validate_credential_presence

    with pytest.raises(ValueError, match="does not match its key"):
        validate_credential_presence(state)
    state["protocol"] = PRESENCE_PROTOCOL_V2
    validate_credential_presence(state)


def test_hybrid_holder_signs_v2_and_checks_hybrid_issuer_receipts(
    hybrid_issuer,
) -> None:
    signer = EphemeralHybridSigner(mldsa65_seed=b"\x03" * 32)
    issuer = "https://mettle.creed.space"
    active_pub = issuer_signing.get_active_public_key()
    assert active_pub is not None
    holder = PresenceHolder(
        signer,
        HolderPolicy(
            issuer_public_keys={},
            issuer_public_keyrings={issuer: {"issuer-hybrid": active_pub}},
            allowed_audiences=frozenset({"service.example"}),
        ),
    )
    state: dict[str, Any] = {
        "protocol": PRESENCE_PROTOCOL_V2,
        "key_fingerprint": holder.key_fingerprint,
        "audience": "service.example",
        "nonce": "n" * 32,
        "transcript_hash": "sha256:" + "a" * 64,
        "sequence": 0,
        "action": "suite:adversarial",
        "completed": False,
    }
    receipt_message = presence_state_signing_bytes(session_id="s-1", presence=state)
    assert json.loads(receipt_message)["protocol"] == PRESENCE_PROTOCOL_V2
    state["issuer_receipt"] = {
        "key_id": "issuer-hybrid",
        "algorithm": "Ed25519",
        "signature": issuer_signing.sign_attestation(receipt_message),
    }
    from mettle.holder import HolderPolicyError

    with pytest.raises(HolderPolicyError, match="does not match the issuer key"):
        holder.authorize_session(issuer=issuer, session_id="s-1", presence=state)
    state["issuer_receipt"]["algorithm"] = HYBRID_ALGORITHM
    holder.authorize_session(issuer=issuer, session_id="s-1", presence=state)
    signature = holder.sign_submission(
        session_id="s-1",
        action="suite:adversarial",
        nonce="n" * 32,
        previous_transcript_hash="sha256:" + "a" * 64,
        payload_hash="sha256:" + "b" * 64,
    )
    message = submission_signing_bytes(
        session_id="s-1",
        action="suite:adversarial",
        nonce="n" * 32,
        previous_transcript_hash="sha256:" + "a" * 64,
        payload_hash="sha256:" + "b" * 64,
        protocol=PRESENCE_PROTOCOL_V2,
    )
    assert issuer_signing.verify_signature(signer.public_key_pem, message, signature)


def test_holder_issuer_receipt_honours_require_pq(
    hybrid_issuer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mettle.holder import HolderPolicyError

    issuer = "https://mettle.creed.space"
    holder = PresenceHolder(
        EphemeralHybridSigner(mldsa65_seed=b"\x04" * 32),
        HolderPolicy(
            issuer_public_keys={},
            issuer_public_keyrings={
                issuer: {"issuer-ed25519": _public_pem(hybrid_issuer)}
            },
            allowed_audiences=frozenset({"service.example"}),
        ),
    )
    state: dict[str, Any] = {
        "protocol": PRESENCE_PROTOCOL_V2,
        "key_fingerprint": holder.key_fingerprint,
        "audience": "service.example",
        "nonce": "n" * 32,
        "transcript_hash": "sha256:" + "a" * 64,
        "sequence": 0,
        "action": "suite:adversarial",
        "completed": False,
    }
    receipt_message = presence_state_signing_bytes(session_id="s-2", presence=state)
    state["issuer_receipt"] = {
        "key_id": "issuer-ed25519",
        "algorithm": "Ed25519",
        "signature": base64.b64encode(hybrid_issuer.sign(receipt_message)).decode(),
    }
    monkeypatch.setenv("METTLE_VCP_REQUIRE_PQ", "true")
    with pytest.raises(HolderPolicyError, match="issuer receipt is invalid"):
        holder.authorize_session(issuer=issuer, session_id="s-2", presence=state)
    monkeypatch.delenv("METTLE_VCP_REQUIRE_PQ")
    holder.authorize_session(issuer=issuer, session_id="s-2", presence=state)


def test_keychain_signer_loads_optional_mldsa_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess

    from mettle.holder import HolderPolicyError, MacOSKeychainEd25519Signer

    ed_key = Ed25519PrivateKey.generate()
    values = {
        "presence-key": _private_pem(ed_key).encode("ascii").hex().encode("ascii"),
        "presence-mldsa-seed": (b"\x04" * 32).hex().encode("ascii") + b"\n",
    }

    def fake_run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        account = command[command.index("-a") + 1]
        return subprocess.CompletedProcess(
            command, 0, stdout=values[account], stderr=b""
        )

    monkeypatch.setattr("mettle.holder.subprocess.run", fake_run)
    signer = MacOSKeychainEd25519Signer(
        service="mettle-holder",
        account="presence-key",
        mldsa_seed_service="mettle-holder",
        mldsa_seed_account="presence-mldsa-seed",
    )
    assert key_protocol(signer.public_key_pem) == PRESENCE_PROTOCOL_V2
    expected = HybridPrivateKey(ed_key, b"\x04" * 32).public_key_tagged()
    assert signer.public_key_pem == expected
    signature = signer.sign(b"keychain-hybrid")
    assert len(signature) == HYBRID_SIGNATURE_LEN
    assert issuer_signing.verify_signature(
        signer.public_key_pem,
        b"keychain-hybrid",
        base64.b64encode(signature).decode("ascii"),
    )
    classic = MacOSKeychainEd25519Signer(
        service="mettle-holder", account="presence-key"
    )
    assert key_protocol(classic.public_key_pem) == PRESENCE_PROTOCOL
    with pytest.raises(HolderPolicyError, match="both a service and an account"):
        MacOSKeychainEd25519Signer(
            service="mettle-holder",
            account="presence-key",
            mldsa_seed_account="presence-mldsa-seed",
        )
    values["presence-mldsa-seed"] = b"zz"
    with pytest.raises(HolderPolicyError, match="64 hexadecimal"):
        MacOSKeychainEd25519Signer(
            service="mettle-holder",
            account="presence-key",
            mldsa_seed_service="mettle-holder",
            mldsa_seed_account="presence-mldsa-seed",
        )
