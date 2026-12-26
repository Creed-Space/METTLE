"""Agent-first acceptance and security checks for MCP control-v1."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import jsonschema  # type: ignore[import-untyped]
import pytest
from fastapi import FastAPI
from mcp.types import CallToolRequestParams

from mettle import mcp_server
from mettle.auth import require_authenticated_user
from mettle.mcp_contract import CONTROL_OUTPUT_SCHEMA, SCHEMA_VERSION
from mettle.router import get_session_manager, router
from mettle.session_manager import SessionManager
from tests.test_rewind_integration import FakeRedis, _make_mock_user


@pytest.fixture(autouse=True)
def clear_session_token_vault():
    mcp_server._session_tokens.clear()
    yield
    mcp_server._session_tokens.clear()


def _response(payload: object, status_code: int = 200) -> MagicMock:
    response = MagicMock()
    response.status_code = status_code
    response.content = b"" if status_code == 204 else b"{}"
    response.json.return_value = payload
    response.raise_for_status.return_value = None
    return response


def _assert_valid(response) -> dict:
    envelope = response.structured_content
    jsonschema.Draft202012Validator(CONTROL_OUTPUT_SCHEMA).validate(envelope)
    assert envelope["schema_version"] == SCHEMA_VERSION
    return envelope


@pytest.mark.asyncio
async def test_every_tool_publishes_output_schema_and_effect_annotations():
    tools = {tool.name: tool for tool in await mcp_server.list_tools()}

    assert len(tools) == 11
    assert "mettle_auto_verify" not in tools
    for tool in tools.values():
        assert tool.output_schema == CONTROL_OUTPUT_SCHEMA
        assert tool.annotations is not None
        assert tool.annotations.open_world_hint is True

    for name in (
        "mettle_list_suites",
        "mettle_get_round_feedback",
    ):
        annotations = tools[name].annotations
        assert annotations is not None
        assert annotations.read_only_hint is True
        assert annotations.idempotent_hint is True
        assert annotations.destructive_hint is False

    for name in ("mettle_get_result", "mettle_get_v2_result", "mettle_get_session"):
        annotations = tools[name].annotations
        assert annotations is not None
        assert annotations.read_only_hint is False
        assert annotations.destructive_hint is False
        assert annotations.idempotent_hint is True

    for name in (
        "mettle_answer_challenge",
        "mettle_verify_suite",
        "mettle_cancel_session",
        "mettle_submit_round",
    ):
        annotations = tools[name].annotations
        assert annotations is not None
        assert annotations.read_only_hint is False
        assert annotations.destructive_hint is True
        assert annotations.idempotent_hint is False


@pytest.mark.asyncio
async def test_quick_start_structured_content_never_exposes_hidden_bearer():
    payload = {
        "session_id": "ses_1",
        "session_token": "secret-token-value",
        "difficulty": "basic",
        "total_challenges": 3,
        "current_challenge": {
            "id": "mtl_1",
            "type": "speed_math",
            "prompt": "Calculate 2 + 2",
            "time_limit_ms": 2500,
        },
    }
    with patch.object(mcp_server, "api_call", AsyncMock(return_value=payload)):
        result = await mcp_server.call_tool("mettle_start_session", {})

    envelope = _assert_valid(result)
    serialized = json.dumps(envelope)
    assert "secret-token-value" not in serialized
    assert "session_token" not in serialized
    assert mcp_server._get_session_token("ses_1") == "secret-token-value"
    assert envelope["snapshot"]["current_challenge"]["id"] == "mtl_1"
    assert "remaining_ms" not in envelope["snapshot"]
    assert envelope["actions"][0]["operation"] == "mettle_answer_challenge"


@pytest.mark.asyncio
async def test_quick_result_is_repeatable_with_one_hidden_capability():
    payload = {
        "verified": True,
        "passed": 3,
        "total": 3,
        "pass_rate": 1.0,
        "results": [],
    }
    call = AsyncMock(return_value=payload)
    mcp_server._remember_session_token("ses_1", "tok_1")
    with patch.object(mcp_server, "api_call", call):
        first = await mcp_server.call_tool("mettle_get_result", {"session_id": "ses_1"})
        second = await mcp_server.call_tool(
            "mettle_get_result", {"session_id": "ses_1"}
        )

    assert _assert_valid(first)["data"] == _assert_valid(second)["data"]
    assert call.await_count == 2
    assert mcp_server._get_session_token("ses_1") == "tok_1"


@pytest.mark.asyncio
async def test_protocol_error_is_bounded_structured_and_non_reflective():
    request = httpx.Request("POST", "https://mettle.sh/api/mettle/sessions")
    response = httpx.Response(
        400,
        request=request,
        text="private upstream stack and supplied participant content",
    )
    error = httpx.HTTPStatusError(
        "private exception", request=request, response=response
    )
    with patch.object(mcp_server, "api_call", AsyncMock(side_effect=error)):
        result = await mcp_server._handle_call_tool(
            MagicMock(),
            CallToolRequestParams(name="mettle_start_v2_session", arguments={}),
        )

    assert result.is_error is True
    serialized = json.dumps(result.structured_content)
    assert "private" not in serialized
    assert "participant content" not in serialized
    assert result.structured_content["error"] == {
        "code": "invalid_request",
        "message": "The request was rejected by the session authority.",
        "retry": "refresh_then_retry",
        "http_status": 400,
    }
    assert len(serialized) < 1000


@pytest.mark.parametrize(
    ("operation", "expected_retry"),
    [
        ("mettle_get_session", "safe_same_operation"),
        ("mettle_submit_round", "refresh_then_retry"),
        ("mettle_start_v2_session", "operator_action_required"),
    ],
)
def test_timeout_retry_guidance_never_blindly_repeats_an_ambiguous_mutation(
    operation: str, expected_retry: str
):
    result = mcp_server.failure(operation, httpx.ReadTimeout("timed out"))

    assert _assert_valid(result)["error"]["retry"] == expected_retry


@pytest.mark.parametrize(
    ("operation", "expected_retry"),
    [
        ("mettle_get_session", "retry_after"),
        ("mettle_verify_suite", "refresh_then_retry"),
        ("mettle_start_session", "operator_action_required"),
    ],
)
def test_server_error_retry_guidance_accounts_for_possible_commit(
    operation: str, expected_retry: str
):
    request = httpx.Request("POST", "https://mettle.sh/api/session")
    response = httpx.Response(503, request=request)
    error = httpx.HTTPStatusError("unavailable", request=request, response=response)

    result = mcp_server.failure(operation, error)

    assert _assert_valid(result)["error"]["retry"] == expected_retry


@pytest.mark.parametrize(
    ("operation", "expected_retry"),
    [
        ("mettle_get_session", "safe_same_operation"),
        ("mettle_submit_round", "refresh_then_retry"),
        ("mettle_start_session", "operator_action_required"),
    ],
)
@pytest.mark.parametrize("error", [httpx.ReadError, httpx.RemoteProtocolError])
def test_lost_connection_is_unavailable_and_may_follow_a_commit(
    operation: str, expected_retry: str, error: type[httpx.TransportError]
):
    envelope = _assert_valid(mcp_server.failure(operation, error("reset by peer")))

    assert envelope["error"]["code"] == "upstream_unavailable"
    assert envelope["error"]["retry"] == expected_retry


@pytest.mark.parametrize(
    "error", [httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout]
)
@pytest.mark.parametrize(
    "operation", ["mettle_get_session", "mettle_submit_round", "mettle_start_session"]
)
def test_a_request_that_never_left_is_safe_to_repeat(
    operation: str, error: type[httpx.TransportError]
):
    envelope = _assert_valid(mcp_server.failure(operation, error("no route")))

    assert envelope["error"]["code"] == "upstream_unavailable"
    assert envelope["error"]["retry"] == "safe_same_operation"


def _http_status_error(status_code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://mettle.sh/api/session")
    return httpx.HTTPStatusError(
        "refused",
        request=request,
        response=httpx.Response(status_code, request=request),
    )


@pytest.mark.parametrize(
    ("operation", "profile"),
    [
        ("mettle_answer_challenge", "quick"),
        ("mettle_cancel_session", "authenticated"),
        ("mettle_get_round_feedback", "authenticated"),
    ],
)
def test_not_found_does_not_abandon_a_session_that_may_be_live(
    operation: str, profile: str
):
    """These answer 404 for a replay, a finished session or an early read."""
    envelope = _assert_valid(
        mcp_server.failure(operation, _http_status_error(404), session_id="ses_a")
    )

    assert envelope["error"]["code"] == "resource_not_found"
    assert envelope["error"]["retry"] == "refresh_then_retry"
    assert [item["operation"] for item in envelope["actions"]] == ["mettle_get_session"]
    assert envelope["actions"][0]["arguments"] == {
        "session_id": "ses_a",
        "profile": profile,
    }


@pytest.mark.asyncio
async def test_inspecting_a_missing_session_offers_a_new_one():
    missing = AsyncMock(side_effect=_http_status_error(404))
    with patch.object(mcp_server, "api_call", missing):
        result = await mcp_server.call_tool(
            "mettle_get_session", {"session_id": "ses_gone"}
        )

    envelope = _assert_valid(result)
    assert envelope["error"]["retry"] == "start_new_resource"
    assert [item["operation"] for item in envelope["actions"]] == [
        "mettle_start_v2_session"
    ]


@pytest.mark.asyncio
async def test_session_inspection_recognises_a_quick_session_without_a_profile():
    call = AsyncMock(
        return_value={
            "session_id": "ses_q",
            "status": "in_progress",
            "completed_challenges": 0,
            "total_challenges": 3,
            "current_challenge": {"id": "mtl_1"},
            "remaining_ms": 0,
        }
    )
    mcp_server._remember_session_token("ses_q", "tok_q")
    with patch.object(mcp_server, "api_call", call):
        result = await mcp_server.call_tool(
            "mettle_get_session", {"session_id": "ses_q"}
        )

    assert _assert_valid(result)["snapshot"]["profile"] == "quick"
    assert _assert_valid(result)["snapshot"]["remaining_ms"] == 0
    assert "at server dispatch: 0ms" in result[0].text
    call.assert_awaited_once_with("/session/ses_q", session_token="tok_q")


def test_oversize_submission_is_the_callers_to_fix():
    envelope = _assert_valid(
        mcp_server.failure(
            "mettle_verify_suite", _http_status_error(413), session_id="ses_a"
        )
    )

    assert envelope["outcome"] == "rejected"
    assert envelope["error"]["code"] == "request_too_large"
    assert envelope["error"]["retry"] == "refresh_then_retry"


@pytest.mark.asyncio
async def test_missing_api_key_names_the_setting():
    with patch.object(mcp_server, "API_KEY", None):
        result = await mcp_server.call_tool("mettle_list_suites", {})

    error = _assert_valid(result)["error"]
    assert error["code"] == "authentication_required"
    assert error["retry"] == "operator_action_required"
    assert "METTLE_API_KEY" in error["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation", "arguments"),
    [
        ("mettle_get_result", {}),
        ("mettle_answer_challenge", {"session_id": "ses_a", "answer": "4"}),
        ("mettle_verify_suite", {"session_id": "ses_a", "suite": "native"}),
        ("mettle_submit_round", {"session_id": "ses_a", "round_num": 1}),
        ("mettle_get_round_feedback", {"session_id": "ses_a"}),
    ],
)
async def test_missing_argument_is_rejected_before_any_request(operation, arguments):
    with patch.object(mcp_server, "api_call", AsyncMock()) as call:
        result = await mcp_server.call_tool(operation, arguments)

    envelope = _assert_valid(result)
    assert envelope["outcome"] == "rejected"
    assert envelope["error"]["code"] == "invalid_request"
    call.assert_not_awaited()


@pytest.mark.asyncio
async def test_unreadable_upstream_response_is_not_blamed_on_the_caller():
    request = httpx.Request("POST", "https://mettle.sh/api/session/start")
    reply = httpx.Response(200, request=request, text="<html>maintenance</html>")
    with patch.object(mcp_server.http_client, "post", AsyncMock(return_value=reply)):
        result = await mcp_server.call_tool("mettle_start_session", {})

    envelope = _assert_valid(result)
    assert envelope["outcome"] == "failed"
    assert envelope["error"]["code"] == "upstream_failure"
    # The session may exist, so starting again blindly could leave two.
    assert envelope["error"]["retry"] == "operator_action_required"
    assert "maintenance" not in json.dumps(envelope)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "offered"),
    [
        ({"session_id": "ses_a"}, [{"session_id": "ses_a", "include_vcp": False}]),
        ({"session_id": "ses_a", "include_vcp": False}, []),
    ],
)
async def test_unavailable_signer_leaves_the_unsigned_result_reachable(
    arguments, offered
):
    unavailable = AsyncMock(side_effect=_http_status_error(503))
    with patch.object(mcp_server, "api_call", unavailable):
        result = await mcp_server.call_tool("mettle_get_v2_result", arguments)

    envelope = _assert_valid(result)
    assert envelope["error"]["code"] == "dependency_unavailable"
    assert [item["arguments"] for item in envelope["actions"]] == offered


@pytest.mark.asyncio
async def test_new_sessions_start_ready():
    quick = {
        "session_id": "ses_1",
        "session_token": "tok_1",
        "difficulty": "basic",
        "total_challenges": 3,
        "current_challenge": {"id": "mtl_1", "prompt": "2 + 2", "time_limit_ms": 2500},
    }
    with patch.object(mcp_server, "api_call", AsyncMock(return_value=quick)):
        started = await mcp_server.call_tool("mettle_start_session", {})

    assert _assert_valid(started)["snapshot"]["status"] == "ready"


@pytest.mark.asyncio
async def test_lost_quick_answer_response_can_be_recovered_from_the_real_api():
    """Drop an accepted answer's response, then follow only the offered actions."""
    import main

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app), base_url="http://testserver"
    ) as client:
        with (
            patch.object(mcp_server, "http_client", client),
            patch.object(mcp_server, "API_URL", "http://testserver/api"),
            patch.object(mcp_server, "API_KEY", None),
        ):
            started = _assert_valid(
                await mcp_server.call_tool("mettle_start_session", {})
            )
            first = started["actions"][0]["arguments"]
            await mcp_server.call_tool(
                "mettle_answer_challenge", {**first, "answer": "unknown"}
            )

            replay = _assert_valid(
                await mcp_server.call_tool(
                    "mettle_answer_challenge", {**first, "answer": "unknown"}
                )
            )
            assert replay["outcome"] == "rejected"
            refresh = replay["actions"][0]
            assert refresh["operation"] == "mettle_get_session"

            current = _assert_valid(
                await mcp_server.call_tool(refresh["operation"], refresh["arguments"])
            )
            following = current["actions"][0]
            assert following["operation"] == "mettle_answer_challenge"
            assert following["arguments"]["challenge_id"] != first["challenge_id"]
            assert current["snapshot"]["current_challenge"]["prompt"]

            resumed = _assert_valid(
                await mcp_server.call_tool(
                    following["operation"],
                    {**following["arguments"], "answer": "unknown"},
                )
            )
            assert resumed["outcome"] == "succeeded"
            for reply in (started, current, resumed):
                remaining = reply["snapshot"]["remaining_ms"]
                assert remaining == reply["data"]["remaining_ms"]
                assert (
                    0
                    <= remaining
                    <= reply["snapshot"]["current_challenge"]["time_limit_ms"]
                )


@pytest.mark.asyncio
@pytest.mark.parametrize("round_num", [True, 0, 6, "1", "1/feedback"])
async def test_round_paths_reject_non_integer_and_out_of_range_values(round_num):
    with patch.object(mcp_server, "api_call", AsyncMock()) as call:
        result = await mcp_server.call_tool(
            "mettle_get_round_feedback",
            {"session_id": "ses_a", "round_num": round_num},
        )

    envelope = _assert_valid(result)
    assert result.is_error is True
    assert envelope["error"]["code"] == "invalid_request"
    call.assert_not_awaited()


@pytest.mark.asyncio
async def test_session_inspection_supports_both_authority_profiles():
    quick = {
        "session_id": "ses_q",
        "status": "in_progress",
        "completed_challenges": 1,
        "total_challenges": 3,
    }
    authenticated = {
        "session_id": "ses_a",
        "status": "challenges_generated",
        "suites": ["native"],
        "suites_completed": [],
        "current_round": 0,
    }
    call = AsyncMock(side_effect=[quick, authenticated])
    mcp_server._remember_session_token("ses_q", "tok_q")
    with patch.object(mcp_server, "api_call", call):
        quick_result = await mcp_server.call_tool(
            "mettle_get_session", {"session_id": "ses_q", "profile": "quick"}
        )
        auth_result = await mcp_server.call_tool(
            "mettle_get_session", {"session_id": "ses_a"}
        )

    quick_envelope = _assert_valid(quick_result)
    auth_envelope = _assert_valid(auth_result)
    assert quick_envelope["snapshot"]["profile"] == "quick"
    assert auth_envelope["snapshot"]["profile"] == "authenticated"
    assert auth_envelope["actions"][0]["operation"] == "mettle_verify_suite"


@pytest.mark.asyncio
async def test_cancel_returns_terminal_snapshot_and_receipt():
    delete = AsyncMock(return_value=_response({}, 204))
    with patch.object(mcp_server, "API_KEY", "mtl_test"):
        with patch.object(mcp_server.http_client, "delete", delete):
            result = await mcp_server.call_tool(
                "mettle_cancel_session", {"session_id": "ses_a"}
            )

    envelope = _assert_valid(result)
    assert envelope["snapshot"]["terminal"] is True
    assert envelope["snapshot"]["status"] == "cancelled"
    assert envelope["receipt"]["accepted"] is True
    assert envelope["actions"] == []


@pytest.mark.asyncio
async def test_first_contact_multi_round_flow_uses_only_schemas_and_structured_state():
    tools = {tool.name: tool for tool in await mcp_server.list_tools()}
    calls = AsyncMock(
        side_effect=[
            {
                "session_id": "ses_novel",
                "status": "challenges_generated",
                "suites": ["novel-reasoning"],
                "suites_completed": [],
                "current_round": 0,
                "challenges": {"novel-reasoning": {"round": 1}},
                "time_budget_ms": 90000,
            },
            {
                "round_num": 1,
                "accuracy": 0.75,
                "errors": [],
                "feedback": {"accuracy": 0.75},
                "time_remaining_ms": 60000,
                "next_round_data": {"round": 2},
            },
            {
                "session_id": "ses_novel",
                "status": "in_progress",
                "suites": ["novel-reasoning"],
                "suites_completed": [],
                "current_round": 1,
            },
            {
                "round": 1,
                "accuracy": 0.75,
                "response_time_ms": 1000,
            },
            {
                "session_id": "ses_novel",
                "status": "in_progress",
                "suites": ["novel-reasoning"],
                "suites_completed": [],
                "current_round": 1,
            },
        ]
    )
    start_args = {"suites": ["novel-reasoning"], "difficulty": "easy"}
    jsonschema.validate(start_args, tools["mettle_start_v2_session"].input_schema)
    with patch.object(mcp_server, "api_call", calls):
        started = await mcp_server.call_tool("mettle_start_v2_session", start_args)
        started_envelope = _assert_valid(started)
        next_action = started_envelope["actions"][0]
        assert next_action["operation"] == "mettle_submit_round"

        round_args = {**next_action["arguments"], "answers": {"pattern": "A"}}
        jsonschema.validate(round_args, tools["mettle_submit_round"].input_schema)
        submitted = await mcp_server.call_tool("mettle_submit_round", round_args)
        submitted_envelope = _assert_valid(submitted)
        assert submitted_envelope["snapshot"]["current_round"] == 1
        assert submitted_envelope["actions"][0]["arguments"]["round_num"] == 2

        feedback_args = {"session_id": "ses_novel", "round_num": 1}
        jsonschema.validate(
            feedback_args, tools["mettle_get_round_feedback"].input_schema
        )
        feedback = await mcp_server.call_tool(
            "mettle_get_round_feedback", feedback_args
        )
        assert _assert_valid(feedback)["data"]["accuracy"] == 0.75


@pytest.mark.asyncio
async def test_authenticated_single_and_multi_round_mcp_journeys_reach_real_routes():
    """Run the adapter against FastAPI and SessionManager, with only Redis faked."""
    redis = FakeRedis()
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[require_authenticated_user] = lambda: _make_mock_user()

    async def manager() -> SessionManager:
        return SessionManager(redis)

    app.dependency_overrides[get_session_manager] = manager
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        with patch.object(mcp_server, "http_client", client):
            with patch.object(mcp_server, "API_URL", "http://testserver/api"):
                with patch.object(mcp_server, "API_KEY", "mtl_test"):
                    single = await mcp_server.call_tool(
                        "mettle_start_v2_session",
                        {"suites": ["native"], "difficulty": "easy"},
                    )
                    single_id = _assert_valid(single)["snapshot"]["session_id"]
                    requests = []

                    async def record_request(request):
                        requests.append(request.method)

                    client.event_hooks["request"].append(record_request)
                    submitted = await mcp_server.call_tool(
                        "mettle_verify_suite",
                        {"session_id": single_id, "suite": "native", "answers": {}},
                    )
                    assert requests == ["POST"]
                    assert _assert_valid(submitted)["snapshot"]["terminal"] is True
                    assert [
                        a["operation"] for a in _assert_valid(submitted)["actions"]
                    ] == ["mettle_get_v2_result"]
                    single_result = await mcp_server.call_tool(
                        "mettle_get_v2_result",
                        {"session_id": single_id, "include_vcp": False},
                    )
                    assert _assert_valid(single_result)["outcome"] == "succeeded"
                    assert (
                        _assert_valid(single_result)["snapshot"]["elapsed_ms"]
                        == _assert_valid(submitted)["snapshot"]["elapsed_ms"]
                    )

                    novel = await mcp_server.call_tool(
                        "mettle_start_v2_session",
                        {"suites": ["novel-reasoning"], "difficulty": "easy"},
                    )
                    novel_envelope = _assert_valid(novel)
                    novel_id = novel_envelope["snapshot"]["session_id"]
                    challenge_names = novel_envelope["data"]["challenges"][
                        "novel-reasoning"
                    ]["challenges"]
                    complete_answer_shape: dict[str, dict[str, object]] = {
                        name: {} for name in challenge_names
                    }
                    round_envelope: dict[str, Any] = {}
                    for round_num in (1, 2):
                        if round_num == 2:
                            # The first response could have been lost: its
                            # feedback still carries what the next round needs.
                            recovered = await mcp_server.call_tool(
                                "mettle_get_round_feedback",
                                {"session_id": novel_id, "round_num": 1},
                            )
                            assert (
                                _assert_valid(recovered)["data"]["next_round_data"]
                                == round_envelope["data"]["next_round_data"]
                            )
                        requests.clear()
                        round_result = await mcp_server.call_tool(
                            "mettle_submit_round",
                            {
                                "session_id": novel_id,
                                "round_num": round_num,
                                "answers": complete_answer_shape,
                            },
                        )
                        assert requests == ["POST"]
                        round_envelope = _assert_valid(round_result)
                        assert round_envelope["snapshot"]["current_round"] == round_num
                        assert round_envelope["outcome"] == "succeeded", json.dumps(
                            round_envelope
                        )
                        assert round_envelope["data"]["round_num"] == round_num
                    assert round_envelope["snapshot"]["terminal"] is True
                    novel_result = await mcp_server.call_tool(
                        "mettle_get_v2_result",
                        {"session_id": novel_id, "include_vcp": False},
                    )
                    assert _assert_valid(novel_result)["outcome"] == "succeeded"


@pytest.mark.asyncio
async def test_failure_emits_bounded_structured_recovery_actions_without_reflecting_invalid_ids():
    # Missing quick vault capability -> start a new quick session
    missing_cap = await mcp_server.call_tool(
        "mettle_get_result", {"session_id": "ses_missing"}
    )
    cap_env = _assert_valid(missing_cap)
    assert cap_env["error"]["code"] == "capability_unavailable"
    assert cap_env["error"]["retry"] == "start_new_resource"
    assert [a["operation"] for a in cap_env["actions"]] == ["mettle_start_session"]

    # State conflict on valid session_id -> inspect session before retrying
    request = httpx.Request(
        "POST", "https://mettle.sh/api/mettle/sessions/ses_a/verify"
    )
    conflict = httpx.HTTPStatusError(
        "conflict", request=request, response=httpx.Response(409, request=request)
    )
    with patch.object(mcp_server, "api_call", AsyncMock(side_effect=conflict)):
        conflict_res = await mcp_server.call_tool(
            "mettle_verify_suite",
            {"session_id": "ses_a", "suite": "native", "answers": {}},
        )
    conflict_env = _assert_valid(conflict_res)
    assert conflict_env["error"]["retry"] == "refresh_then_retry"
    assert conflict_env["actions"] == [
        {
            "operation": "mettle_get_session",
            "title": "Inspect the current session before retrying",
            "mutation": False,
            "idempotent": True,
            "arguments": {"session_id": "ses_a", "profile": "authenticated"},
        }
    ]

    # Invalid / injection-shaped session_id must NEVER be echoed in recovery actions
    bad_res = await mcp_server.call_tool(
        "mettle_verify_suite",
        {"session_id": "../secret_leak", "suite": "native", "answers": {}},
    )
    bad_env = _assert_valid(bad_res)
    assert bad_env["actions"] == []
    assert "secret_leak" not in json.dumps(bad_env)


def test_multi_round_session_actions_advertise_round_feedback_after_round_one():
    from mettle.mcp_contract import session_actions

    actions = session_actions(
        {
            "session_id": "ses_novel",
            "profile": "authenticated",
            "status": "in_progress",
            "terminal": False,
            "suites": ["novel-reasoning"],
            "suites_completed": [],
            "current_round": 1,
        }
    )
    assert actions[0]["operation"] == "mettle_submit_round"
    assert actions[0]["arguments"] == {"session_id": "ses_novel", "round_num": 2}
    assert actions[1]["operation"] == "mettle_get_round_feedback"
    assert actions[1]["arguments"] == {"session_id": "ses_novel", "round_num": 1}
    assert actions[1]["mutation"] is False
    assert actions[1]["idempotent"] is True


@pytest.mark.asyncio
async def test_legacy_refresh_failure_preserves_submission_and_only_offers_read():
    calls = AsyncMock(
        side_effect=[
            {"suite": "native", "score": 0.5, "passed": False},
            httpx.ReadTimeout("lost refresh"),
        ]
    )
    with patch.object(mcp_server, "api_call", calls):
        response = await mcp_server.call_tool(
            "mettle_verify_suite",
            {"session_id": "ses_old", "suite": "native", "answers": {}},
        )
    envelope = _assert_valid(response)
    assert calls.await_args_list[0].args[1] == "POST"
    assert calls.await_args_list[1].args == ("/mettle/sessions/ses_old",)
    assert envelope["outcome"] == "succeeded"
    assert envelope["receipt"]["accepted"]
    assert "snapshot" not in envelope
    assert [a["operation"] for a in envelope["actions"]] == ["mettle_get_session"]
    assert not envelope["actions"][0]["mutation"]


@pytest.mark.parametrize("round_num", [None, 1, 3])
async def test_stale_post_commit_refresh_cannot_suggest_repeating_accepted_work(
    round_num,
):
    suite = "native" if round_num is None else "novel-reasoning"
    reply = (
        {"suite": suite, "passed": False, "score": 0.5}
        if round_num is None
        else {
            "round_num": round_num,
            "accuracy": 0.5,
            "next_round_data": {"next": True} if round_num < 3 else None,
        }
    )
    stale = {
        "session_id": "ses_old",
        "status": "in_progress",
        "suites": [suite],
        "suites_completed": [],
        "current_round": 0,
    }
    calls = AsyncMock(side_effect=[reply, stale])
    with patch.object(mcp_server, "api_call", calls):
        response = await mcp_server.call_tool(
            "mettle_verify_suite" if round_num is None else "mettle_submit_round",
            {
                "session_id": "ses_old",
                "answers": {},
                **({"suite": suite} if round_num is None else {"round_num": round_num}),
            },
        )
    envelope = _assert_valid(response)
    assert envelope["outcome"] == "succeeded"
    assert envelope["receipt"]["accepted"]
    assert "snapshot" not in envelope
    assert [a["operation"] for a in envelope["actions"]] == ["mettle_get_session"]


@pytest.mark.parametrize(
    ("operation", "arguments", "quick"),
    [
        ("mettle_answer_challenge", {"challenge_id": "mtl_1", "answer": "4"}, True),
        ("mettle_get_session", {}, True),
        ("mettle_get_result", {}, True),
        ("mettle_get_session", {}, False),
        ("mettle_verify_suite", {"suite": "native", "answers": {}}, False),
        ("mettle_submit_round", {"round_num": 1, "answers": {}}, False),
        ("mettle_get_v2_result", {"include_vcp": True}, False),
    ],
)
async def test_gone_session_only_offers_restart_for_the_original_profile(
    operation, arguments, quick
):
    if quick:
        mcp_server._remember_session_token("ses_old", "held")

    async def gone(*args, **kwargs):
        mcp_server._session_tokens.clear()
        raise _http_status_error(410)

    with patch.object(mcp_server, "api_call", gone):
        response = await mcp_server.call_tool(
            operation, {"session_id": "ses_old", **arguments}
        )
    envelope = _assert_valid(response)
    assert envelope["outcome"] == "rejected"
    assert envelope["error"]["http_status"] == 410
    assert envelope["error"]["retry"] == "start_new_resource"
    (restart,) = envelope["actions"]
    assert restart["operation"] == (
        "mettle_start_session" if quick else "mettle_start_v2_session"
    )
    assert restart["mutation"] and not restart["idempotent"]
    assert "ses_old" not in json.dumps(envelope)


async def test_gone_legacy_refresh_keeps_receipt_without_offering_another_read():
    calls = AsyncMock(
        side_effect=[
            {"suite": "native", "score": 0.5, "passed": False},
            _http_status_error(410),
        ]
    )
    with patch.object(mcp_server, "api_call", calls):
        response = await mcp_server.call_tool(
            "mettle_verify_suite",
            {"session_id": "ses_old", "suite": "native", "answers": {}},
        )
    envelope = _assert_valid(response)
    assert envelope["outcome"] == "succeeded"
    assert envelope["receipt"]["accepted"]
    assert [a["operation"] for a in envelope["actions"]] == ["mettle_start_v2_session"]


async def test_expired_authenticated_status_offers_only_a_fresh_attempt():
    reply = {"session_id": "ses_old", "status": "expired", "suites": ["native"]}
    with patch.object(mcp_server, "api_call", AsyncMock(return_value=reply)):
        response = await mcp_server.call_tool(
            "mettle_get_session", {"session_id": "ses_old", "profile": "authenticated"}
        )
    envelope = _assert_valid(response)
    assert envelope["snapshot"]["terminal"] is True
    assert [a["operation"] for a in envelope["actions"]] == ["mettle_start_v2_session"]
