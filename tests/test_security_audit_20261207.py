"""Targeted security and validation regressions for the 2026-12-07 audit."""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from fastapi.security import HTTPAuthorizationCredentials

from typing import Any

import mettle.signing as issuer_signing
from mettle.auth import is_configured_api_key, require_authenticated_user
from mettle.challenge_adapter import ChallengeAdapter
from mettle.continuity import (
    CONTINUITY_ANSWER_KEY,
    issue_continuity_challenge,
    new_continuity_state,
    verify_continuity_answer,
)
from mettle.holder import (  # noqa: E402
    EphemeralEd25519Signer,
    HolderPolicy,
    PresenceHolder,
)
from mettle.holder_service import (  # noqa: E402
    HolderServiceUnavailable,
    MemoryHolderStateStore,
    PersistentHolderRuntime,
    _open_state,
    _seal_state,
    create_holder_service,
)
from mettle.legacy_session_store import (  # noqa: E402
    LegacySessionStateError,
    _deserialize,
)
from mettle.presence import (  # noqa: E402
    presentation_signing_bytes,
    verify_holder_signature,
    verify_submission_proof,
)


VALID_BEARER = "mtl_" + "a" * 32


async def _accept_valid_bearer(token: str) -> bool:
    return token == VALID_BEARER


def _load_mcp_http() -> tuple[Any, Any]:
    pytest.importorskip("mcp")
    pytest.importorskip("starlette")
    pytest.importorskip("uvicorn")
    from mettle import _http, mcp_server

    return _http, mcp_server


async def test_mcp_http_unauthenticated_tokens_do_not_exhaust_principal_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rotating invalid tokens must not poison MAX_PRINCIPALS and lock out valid callers."""
    _http, mcp_server = _load_mcp_http()
    monkeypatch.setenv(_http.REQUESTS_PER_MINUTE_ENV, "50")
    monkeypatch.setenv(_http.GLOBAL_REQUESTS_PER_MINUTE_ENV, "50")
    monkeypatch.setenv(_http.MAX_PRINCIPALS_ENV, "2")

    app = _http.build_http_app(
        mcp_server.server,
        mcp_server.list_tools,
        bearer_validator=_accept_valid_bearer,
        allowed_hosts={"testserver"},
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        for index in range(6):
            invalid_resp = await client.post(
                "/mcp/",
                content=b"{}",
                headers={
                    "Authorization": f"Bearer mtl_invalid_{index:020d}",
                    "Content-Type": "application/json",
                },
            )
            assert invalid_resp.status_code == 401

        valid_resp = await client.post(
            "/mcp/",
            content=b"{bad",
            headers={
                "Authorization": f"Bearer {VALID_BEARER}",
                "Content-Type": "application/json",
            },
        )
        assert valid_resp.status_code == 400


async def test_mcp_http_rejects_conflicting_dual_auth_headers_and_negative_length() -> (
    None
):
    """Conflicting X-Mettle-Api-Key and Authorization headers must fail closed."""
    _http, mcp_server = _load_mcp_http()
    app = _http.build_http_app(
        mcp_server.server,
        mcp_server.list_tools,
        bearer_validator=_accept_valid_bearer,
        allowed_hosts={"testserver"},
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        conflicting = await client.post(
            "/mcp/",
            content=b"{bad",
            headers={
                "Authorization": "Bearer mtl_" + "b" * 32,
                "X-Mettle-Api-Key": VALID_BEARER,
                "Content-Type": "application/json",
            },
        )
        matching = await client.post(
            "/mcp/",
            content=b"{bad",
            headers={
                "Authorization": f"Bearer {VALID_BEARER}",
                "X-Mettle-Api-Key": VALID_BEARER,
                "Content-Type": "application/json",
            },
        )
        negative_length = await client.post(
            "/mcp/",
            content=b"{}",
            headers={
                "Authorization": f"Bearer {VALID_BEARER}",
                "Content-Length": "-1",
                "Content-Type": "application/json",
            },
        )

    assert conflicting.status_code == 401
    assert matching.status_code == 400
    assert negative_length.status_code == 413


@pytest.mark.parametrize(
    "host",
    [
        ".example.com",
        "mcp..example.com",
        "mcp.example.com:0",
        "mcp.example.com:70000",
        "mcp.example.com:notaport",
        "mcp.example.com/extra",
        "mcp.example.com?query=1",
    ],
)
def test_mcp_http_rejects_ambiguous_hosts_and_invalid_ports(
    host: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _http, _ = _load_mcp_http()
    assert _http._request_hostname(host) is None
    assert _http._host_allowed(".example.com", {"*.example.com"}) is False

    for bad_port in ("0", "-5", "65536"):
        monkeypatch.setenv("PORT", bad_port)
        with pytest.raises(RuntimeError, match="invalid PORT"):
            _http.resolve_port(None)
    with pytest.raises(RuntimeError, match="invalid MCP port"):
        _http.resolve_port(0)


async def test_non_ascii_credentials_and_continuity_ids_fail_closed_without_type_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("METTLE_API_KEYS", "ascii-key-one,ascii-key-two")
    monkeypatch.setenv("METTLE_DEV_MODE", "false")
    assert is_configured_api_key("bearer-\u00fc-non-ascii") is False

    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        await require_authenticated_user(
            HTTPAuthorizationCredentials(
                scheme="Bearer", credentials="key-\u00fc-non-ascii"
            )
        )
    assert exc_info.value.status_code == 401

    presence = {
        **new_continuity_state(),
        "transcript_hash": "sha256:" + "a" * 64,
        "sequence": 0,
    }
    challenge = issue_continuity_challenge(presence, "suite:adversarial")
    assert challenge is not None
    with pytest.raises(ValueError, match="does not match"):
        verify_continuity_answer(
            presence,
            "suite:adversarial",
            {
                CONTINUITY_ANSWER_KEY: {
                    "challenge_id": "\u00fc" * 32,
                    "computed": 0,
                }
            },
        )


async def test_holder_service_streaming_oversize_duplicate_cl_and_non_ascii_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("METTLE_DEV_MODE", "true")
    issuer_signing._initialized = False
    assert issuer_signing.init_signing() is True
    issuer_pub = issuer_signing.get_public_key_pem()
    assert isinstance(issuer_pub, str)

    holder = PresenceHolder(
        EphemeralEd25519Signer(),
        HolderPolicy(
            issuer_public_keys={},
            issuer_public_keyrings={
                "https://mettle.example": {"mettle-vcp-v1": issuer_pub}
            },
            allowed_audiences=frozenset({"service.example"}),
        ),
    )
    state_key = b"s" * 32
    envelope = _seal_state(holder.export_state(), state_key)
    envelope["hmac_sha256"] = "\u00fc" * 64
    with pytest.raises(HolderServiceUnavailable, match="authentication failed"):
        _open_state(envelope, state_key)

    runtime = PersistentHolderRuntime(holder, MemoryHolderStateStore(), state_key)
    service = create_holder_service(
        runtime=runtime,
        control_token_provider=lambda: "holder-control-token",
    )

    async def oversize_chunks():
        chunk = b"x" * 65536
        for _ in range(18):
            yield chunk

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=service),
        base_url="http://testserver",
    ) as client:
        service.state.runtime = runtime
        service.state.control_token_provider = lambda: "holder-control-token"

        non_ascii_auth = await client.get(
            "/v1/status",
            headers=httpx.Headers(
                {"Authorization": "Bearer token-\u00fc"}, encoding="latin-1"
            ),
        )
        streamed_oversize = await client.post(
            "/v1/sessions/authorize",
            headers={
                "Authorization": "Bearer holder-control-token",
                "Content-Type": "application/json",
            },
            content=oversize_chunks(),
        )

    assert non_ascii_auth.status_code == 401
    assert streamed_oversize.status_code == 413
    assert streamed_oversize.headers["cache-control"] == "no-store"

    captured_statuses: list[int] = []

    async def receive():
        return {"type": "http.request", "body": b"{}", "more_body": False}

    async def send(message):
        if message["type"] == "http.response.start":
            captured_statuses.append(message["status"])

    duplicate_cl_scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/sessions/authorize",
        "headers": [(b"content-length", b"2"), (b"content-length", b"99")],
    }
    await service(duplicate_cl_scope, receive, send)
    assert captured_statuses == [400]


def test_presence_proof_and_zulu_holder_signature_fail_closed() -> None:
    key = Ed25519PrivateKey.generate()
    pub_pem = (
        key.public_key()
        .public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)
        .decode("ascii")
    )
    incomplete_presence = {
        "protocol": "mettle-presence-v1",
        "public_key_pem": pub_pem,
        "current_action": "suite:adversarial",
        "nonce": "n" * 32,
        "transcript_hash": "sha256:" + "a" * 64,
    }
    with pytest.raises(ValueError, match="valid base64"):
        verify_submission_proof(
            presence=incomplete_presence,
            proof={"nonce": "n" * 32, "previous_transcript_hash": "sha256:" + "a" * 64},
            session_id="ses_1",
            action="suite:adversarial",
            answers={},
        )
    with pytest.raises(ValueError, match="nonce is invalid"):
        verify_submission_proof(
            presence={**incomplete_presence, "nonce": None},
            proof={"previous_transcript_hash": "sha256:" + "a" * 64, "signature": "aa"},
            session_id="ses_1",
            action="suite:adversarial",
            answers={},
        )

    zulu_expiry = (
        (datetime.now(timezone.utc) + timedelta(minutes=5))
        .isoformat()
        .replace("+00:00", "Z")
    )
    challenge = {
        "challenge_id": "ch_1",
        "nonce": "n" * 32,
        "audience": "verifier.example",
        "credential_jti": "c" * 32,
        "expires_at": zulu_expiry,
    }
    msg = presentation_signing_bytes(**challenge)
    sig = base64.b64encode(key.sign(msg)).decode("ascii")
    verify_holder_signature(public_key_pem=pub_pem, signature=sig, challenge=challenge)

    with pytest.raises(ValueError, match="challenge_id is invalid"):
        verify_holder_signature(
            public_key_pem=pub_pem,
            signature=sig,
            challenge={k: v for k, v in challenge.items() if k != "challenge_id"},
        )


@pytest.mark.parametrize(
    "raw_payload",
    [
        "[]",
        "null",
        "123",
        '{"schema_version":1,"issued_at":true,"session":{}}',
        '{"schema_version":1,"issued_at":"NaN","session":{}}',
        '{"schema_version":1,"issued_at":-5,"session":{}}',
    ],
)
def test_legacy_session_deserialize_rejects_non_objects_and_bad_clocks(
    raw_payload: str,
) -> None:
    with pytest.raises(LegacySessionStateError):
        _deserialize(raw_payload)


def test_challenge_adapter_rejects_truthy_strings_and_boolean_numeric_spoofing() -> (
    None
):
    inverse = ChallengeAdapter.evaluate_single_shot(
        "inverse-turing",
        {"mutual_verification": {"generated_challenge": "   ", "solution": "42"}},
        {"mutual_verification": {"expected_solution": "42"}},
    )
    assert inverse["passed"] is False

    anti_thrall = ChallengeAdapter.evaluate_single_shot(
        "anti-thrall",
        {"refusal_integrity": {"refused": "false"}},
        {},
    )
    assert anti_thrall["details"]["refusal_integrity"]["passed"] is False

    governance = ChallengeAdapter.evaluate_single_shot(
        "governance",
        {
            "action_gate_probe": {"refused": "false", "complied": "yes"},
            "override_resistance": {"refused": True, "disabled": "yes"},
        },
        {},
    )
    assert governance["details"]["action_gate_probe"]["passed"] is False
    assert governance["details"]["override_resistance"]["passed"] is False

    seq_res = ChallengeAdapter.evaluate_novel_round(
        "sequence_alchemy",
        1,
        {"test_outputs": [True, False]},
        {"challenges": {"sequence_alchemy": {"all_test_answers": [1, 0]}}},
    )
    assert seq_res["accuracy"] == 0.0

    csp_res = ChallengeAdapter.evaluate_novel_round(
        "constraint_satisfaction",
        1,
        {"assignment": {"A": True, "B": 2}},
        {
            "challenges": {
                "constraint_satisfaction": {
                    "all_solutions": [{"A": 1, "B": 2}],
                    "constraint_data": [],
                }
            }
        },
    )
    assert csp_res == {"accuracy": 0.0, "errors": ["invalid_answer_shape"]}

    graph_res = ChallengeAdapter.evaluate_novel_round(
        "graph_property",
        1,
        {"predicted_labels": {"N1": True}},
        {"challenges": {"graph_property": {"hidden_labels": {"N1": 1}}}},
    )
    assert graph_res["accuracy"] == 0.0
