"""Tests for mettle._http — the Streamable HTTP transport for the MCP server.

Covers:
- A real over-the-wire handshake: bind a live uvicorn server, run the MCP
  initialize + tools/list round-trip, and assert the same eleven tools the stdio
  arm advertises.
- The hardening branches, which are the reason this module exists: POST-only
  (405), malformed body (clean -32700, no stack trace), oversize body (413),
  and the non-loopback bind guard.
- The $PORT-vs---port precedence that hosted platforms depend on.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket
from types import SimpleNamespace

import httpx
import httpx2
import pytest

# The MCP server is an optional extra (`pip install 'mettle-verifier[mcp]'`),
# and the HTTP transport additionally needs starlette/uvicorn. Guard the whole
# module the same way tests/test_mcp_server.py does. CI installs
# requirements-mcp.txt, so these do not silently skip there.
pytest.importorskip("mcp")
pytest.importorskip("starlette")
pytest.importorskip("uvicorn")

from mettle import _http, mcp_server  # noqa: E402
from tests.test_mcp_server import EXPECTED_TOOLS, assert_mcp_branding  # noqa: E402


TEST_BEARER = "mtl_" + "a" * 32


async def _accept_test_bearer(token: str) -> bool:
    return token == TEST_BEARER


def _free_port() -> int:
    """Reserve an ephemeral port and hand back the number."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextlib.asynccontextmanager
async def _live_server():
    """Run the HTTP app on a real loopback port; yield its /mcp URL."""
    import uvicorn

    port = _free_port()
    config = uvicorn.Config(
        _http.build_http_app(
            mcp_server.server,
            mcp_server.list_tools,
            bearer_validator=_accept_test_bearer,
        ),
        host="127.0.0.1",
        port=port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    try:
        for _ in range(200):  # up to ~10s for the socket to come up
            if server.started:
                break
            await asyncio.sleep(0.05)
        assert server.started, "uvicorn did not start"
        # Exercise the documented bare path over a real socket. The app must
        # handle it directly rather than relying on a scheme-sensitive 307.
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        server.should_exit = True
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(task, timeout=10)


def _asgi_client() -> httpx.AsyncClient:
    """Client wired straight to the ASGI app.

    Usable for every check that our gate answers *before* delegating to the
    session manager, so no lifespan startup is required.
    """
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(
            app=_http.build_http_app(
                mcp_server.server,
                mcp_server.list_tools,
                bearer_validator=_accept_test_bearer,
                allowed_hosts={"testserver"},
            )
        ),
        base_url="http://testserver",
        headers={"Authorization": f"Bearer {TEST_BEARER}"},
    )


# === real handshake ===


async def test_http_handshake_lists_tools():
    """initialize + tools/list over Streamable HTTP returns the full tool set."""
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    async with _live_server() as url:
        async with httpx2.AsyncClient(
            headers={"Authorization": f"Bearer {TEST_BEARER}"}
        ) as authenticated_client:
            async with streamable_http_client(
                url, http_client=authenticated_client
            ) as (read, write):
                async with ClientSession(read, write) as session:
                    initialized = await session.initialize()
                    result = await session.list_tools()

    assert_mcp_branding(initialized.server_info, result.tools)
    names = {t.name for t in result.tools}
    assert names == EXPECTED_TOOLS
    assert len(names) == 11


async def test_health_endpoint():
    async with _asgi_client() as client:
        response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_server_card_matches_canonical_tool_surface():
    """Static discovery must stay identical to tools/list and exclude the solver."""
    async with _asgi_client() as client:
        response = await client.get("/.well-known/mcp/server-card.json")

    assert response.status_code == 200
    assert response.headers["cache-control"] == "public, max-age=300"
    card = response.json()
    assert card["serverInfo"] == {"name": "mettle", "version": "0.5.14"}
    assert card["authentication"]["required"] is True
    assert card["authentication"]["schemes"][0]["scheme"] == "bearer"
    assert card["resources"] == []
    assert card["prompts"] == []

    card_tools = card["tools"]
    canonical_tools = [
        tool.model_dump(mode="json", by_alias=True, exclude_none=True)
        for tool in await mcp_server.list_tools()
    ]
    assert card_tools == canonical_tools
    names = {tool["name"] for tool in card_tools}
    assert names == EXPECTED_TOOLS
    assert len(names) == 11
    assert "mettle_auto_verify" not in names


async def test_replayed_request_body_disconnects_after_one_delivery():
    """The MCP adapter must not replay one request body more than once."""
    receive = _http._replay(b'{"jsonrpc":"2.0"}')
    first = await receive()
    second = await receive()
    assert first == {
        "type": "http.request",
        "body": b'{"jsonrpc":"2.0"}',
        "more_body": False,
    }
    assert second == {"type": "http.disconnect"}


# === hardening ===


@pytest.mark.parametrize("method", ["GET", "DELETE"])
async def test_non_post_methods_rejected_immediately(method):
    """GET would otherwise hold an idle SSE stream open (connection exhaustion)."""
    async with _asgi_client() as client:
        response = await client.request(method, "/mcp/")

    assert response.status_code == 405
    assert response.headers["allow"] == "POST"
    body = response.json()
    assert body["jsonrpc"] == "2.0"
    assert body["error"]["code"] == -32600


async def test_malformed_body_returns_clean_parse_error():
    """Malformed JSON yields -32700 and leaks no internals (CWE-209)."""
    async with _asgi_client() as client:
        response = await client.post(
            "/mcp/",
            content=b"{not json at all",
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 400
    body = response.json()
    assert body["error"]["code"] == -32700
    assert body["error"]["message"] == "Parse error"
    # No stack trace, install path, or payload echo.
    raw = response.text
    for leak in ("Traceback", "site-packages", "/Users/", "not json at all"):
        assert leak not in raw


async def test_oversize_body_rejected():
    """A body above the cap is refused rather than buffered."""
    payload = b'{"padding":"' + b"A" * (_http.MAX_BODY_BYTES + 1024) + b'"}'
    async with _asgi_client() as client:
        response = await client.post(
            "/mcp/", content=payload, headers={"content-type": "application/json"}
        )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == -32600


async def test_oversize_body_rejected_without_content_length():
    """The streaming path must also cap when content-length is absent/chunked."""

    async def chunks():
        chunk = b"A" * 65536
        for _ in range((_http.MAX_BODY_BYTES // len(chunk)) + 2):
            yield chunk

    async with _asgi_client() as client:
        response = await client.post(
            "/mcp/", content=chunks(), headers={"content-type": "application/json"}
        )

    assert response.status_code == 413


async def test_bad_content_length_header_rejected():
    async with _asgi_client() as client:
        response = await client.post(
            "/mcp/",
            content=b"{}",
            headers={
                "content-length": "not-a-number",
                "content-type": "application/json",
            },
        )
    assert response.status_code == 413


async def test_valid_json_reaches_the_session_manager():
    """The gate must replay the buffered body, not swallow it."""
    async with _live_server() as url:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                url + "/",
                content=json.dumps(
                    {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
                ),
                headers={
                    "content-type": "application/json",
                    "accept": "application/json, text/event-stream",
                    "authorization": f"Bearer {TEST_BEARER}",
                },
            )

    # Reached the MCP layer: a protocol-level answer, not our 400/405/413 gate.
    assert response.status_code == 200
    assert "tools" in response.text


async def test_mcp_requires_authoritative_bearer_authentication():
    async with _asgi_client() as client:
        missing = await client.post(
            "/mcp/",
            content=b"{}",
            headers={"Authorization": "", "Content-Type": "application/json"},
        )
        invalid = await client.post(
            "/mcp/",
            content=b"{}",
            headers={
                "Authorization": "Bearer mtl_" + "b" * 32,
                "Content-Type": "application/json",
            },
        )

    assert missing.status_code == 401
    assert missing.headers["www-authenticate"] == "Bearer"
    assert invalid.status_code == 401


async def test_bare_mcp_path_never_redirects_before_authentication():
    """A reverse proxy cannot turn slash canonicalization into a downgrade."""
    async with _asgi_client() as client:
        response = await client.post(
            "/mcp",
            content=b"{}",
            headers={"Authorization": "", "Content-Type": "application/json"},
            follow_redirects=False,
        )

    assert response.status_code == 401
    assert "location" not in response.headers


async def test_mcp_rejects_untrusted_host_origin_and_content_type():
    async with _asgi_client() as client:
        bad_host = await client.post(
            "/mcp/",
            content=b"{}",
            headers={"Host": "attacker.example", "Content-Type": "application/json"},
        )
        bad_origin = await client.post(
            "/mcp/",
            content=b"{}",
            headers={
                "Origin": "https://attacker.example",
                "Content-Type": "application/json",
            },
        )
        text_plain = await client.post(
            "/mcp/",
            content=b"{}",
            headers={"Content-Type": "text/plain"},
        )

    assert bad_host.status_code == 421
    assert bad_origin.status_code == 403
    assert text_plain.status_code == 415


async def test_mcp_enforces_per_caller_request_budget(monkeypatch):
    monkeypatch.setenv(_http.REQUESTS_PER_MINUTE_ENV, "1")
    app = _http.build_http_app(
        mcp_server.server,
        mcp_server.list_tools,
        bearer_validator=_accept_test_bearer,
        allowed_hosts={"testserver"},
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
        headers={"Authorization": f"Bearer {TEST_BEARER}"},
    ) as client:
        first = await client.post(
            "/mcp/", content=b"{bad", headers={"Content-Type": "application/json"}
        )
        second = await client.post(
            "/mcp/", content=b"{bad", headers={"Content-Type": "application/json"}
        )

    assert first.status_code == 400
    assert second.status_code == 429
    # The window is a minute long, so "try again in a second" would be wrong.
    assert 50 <= int(second.headers["retry-after"]) <= 60


def _post_through(app, address: str = "10.0.0.5"):
    """Send one unparsable body, which only an accepted key gets as far as."""

    async def post(token: str) -> httpx.Response:
        transport = httpx.ASGITransport(app=app, client=(address, 4321))
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return await client.post(
                "/mcp/",
                content=b"{bad",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
            )

    return post


async def test_invalid_keys_from_one_proxy_do_not_lock_its_other_callers_out(
    monkeypatch,
):
    """Behind a proxy every caller arrives from the proxy's address."""
    monkeypatch.setenv(_http.REQUESTS_PER_MINUTE_ENV, "3")
    monkeypatch.setenv(_http.GLOBAL_REQUESTS_PER_MINUTE_ENV, "8")
    newcomer, latecomer = "mtl_" + "n" * 32, "mtl_" + "l" * 32

    async def accept_known_keys(token: str) -> bool:
        return token in {TEST_BEARER, newcomer, latecomer}

    post = _post_through(
        _http.build_http_app(
            mcp_server.server,
            mcp_server.list_tools,
            bearer_validator=accept_known_keys,
            allowed_hosts={"testserver"},
        )
    )
    assert (await post(TEST_BEARER)).status_code == 400
    flood = [await post("mtl_" + str(index) * 32) for index in range(4)]
    assert [reply.status_code for reply in flood] == [401] * 4
    # More failures than one caller's own budget, and a new caller still gets in.
    assert (await post(newcomer)).status_code == 400

    flood = [await post("mtl_" + str(index) * 32) for index in range(4, 9)]
    assert [reply.status_code for reply in flood] == [401] * 4 + [429]
    assert 50 <= int(flood[-1].headers["retry-after"]) <= 60
    # Once the server-wide budget is spent, only keys it already knows get in.
    assert (await post(TEST_BEARER)).status_code == 400
    assert (await post(latecomer)).status_code == 429


async def test_the_key_forgotten_first_is_the_one_unused_for_longest(monkeypatch):
    """A caller in regular use must keep its own budget however long the list gets."""
    monkeypatch.setenv(_http.MAX_PRINCIPALS_ENV, "2")
    monkeypatch.setenv(_http.GLOBAL_REQUESTS_PER_MINUTE_ENV, "4")
    clock = [1000.0]
    monkeypatch.setattr(_http, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    regular, idle, newcomer = ("mtl_" + letter * 32 for letter in "rin")

    async def accept_known_keys(token: str) -> bool:
        return token in {regular, idle, newcomer}

    post = _post_through(
        _http.build_http_app(
            mcp_server.server,
            mcp_server.list_tools,
            bearer_validator=accept_known_keys,
            allowed_hosts={"testserver"},
        )
    )
    for token in (regular, idle, regular, newcomer):
        assert (await post(token)).status_code == 400
        clock[0] += 61
    flood = [await post("mtl_" + str(index) * 32) for index in range(5)]
    assert [reply.status_code for reply in flood] == [401] * 4 + [429]
    assert (await post(regular)).status_code == 400
    assert (await post(idle)).status_code == 429


async def test_accepted_keys_are_checked_over_connections_of_their_own(monkeypatch):
    """A flood of unknown keys must not use up the connections they need."""
    clients: list[object] = []

    async def check_upstream(token: str, *, client: object = None) -> bool:
        clients.append(client)
        return token == TEST_BEARER

    clock = [1000.0]
    monkeypatch.setattr(_http, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(_http, "_validate_bearer_upstream", check_upstream)
    post = _post_through(
        _http.build_http_app(
            mcp_server.server, mcp_server.list_tools, allowed_hosts={"testserver"}
        )
    )
    await post(TEST_BEARER)
    clock[0] += 31  # past the time an accepted key is trusted without a check
    await post(TEST_BEARER)
    await post("mtl_" + "u" * 32)
    first, again, unknown = clients
    assert first is unknown
    assert again is not unknown


async def test_key_checks_are_capped_across_client_addresses(monkeypatch):
    """Changing address must not buy more requests to the key authority."""
    monkeypatch.setenv(_http.GLOBAL_REQUESTS_PER_MINUTE_ENV, "5")
    checks: list[str] = []

    async def refuse(token: str) -> bool:
        checks.append(token)
        return False

    app = _http.build_http_app(
        mcp_server.server,
        mcp_server.list_tools,
        bearer_validator=refuse,
        allowed_hosts={"testserver"},
    )
    replies = [
        await _post_through(app, f"10.0.0.{index}")(f"mtl_{index:032d}")
        for index in range(1, 9)
    ]
    assert [reply.status_code for reply in replies] == [401] * 5 + [429] * 3
    assert len(checks) == 5


async def test_an_authority_outage_does_not_outlast_itself(monkeypatch):
    monkeypatch.setenv(_http.REQUESTS_PER_MINUTE_ENV, "3")
    online = False

    async def flaky_authority(token: str) -> bool:
        if not online:
            raise RuntimeError("authority down")
        return True

    post = _post_through(
        _http.build_http_app(
            mcp_server.server,
            mcp_server.list_tools,
            bearer_validator=flaky_authority,
            allowed_hosts={"testserver"},
        )
    )
    outage = [await post(f"mtl_{index:032d}") for index in range(6)]
    assert [reply.status_code for reply in outage] == [503] * 6
    online = True
    assert (await post("mtl_" + "n" * 32)).status_code == 400


async def test_unusable_bodies_and_keys_are_refused_cleanly():
    app = _http.build_http_app(
        mcp_server.server,
        mcp_server.list_tools,
        bearer_validator=_accept_test_bearer,
        allowed_hosts={"testserver"},
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        headers = {"Content-Type": "application/json"}
        nested = await client.post(
            "/mcp/",
            content=b"[" * 200_000,
            headers={**headers, "Authorization": f"Bearer {TEST_BEARER}"},
        )
        # Keys are ASCII, so any other byte is a bad key and not a server fault.
        latin = await client.post(
            "/mcp/",
            content=b"{}",
            headers={
                b"Content-Type": b"application/json",
                b"Authorization": b"Bearer mtl_" + b"\xe9" * 32,
            },
        )
    assert nested.status_code == 400
    assert nested.json()["error"]["code"] == -32700
    assert latin.status_code == 401


async def test_valid_keys_are_checked_upstream_at_most_twice_a_minute(monkeypatch):
    clock = [1000.0]
    checks: list[str] = []

    async def check_upstream(token: str, *, client: object = None) -> bool:
        checks.append(token)
        return token == TEST_BEARER

    monkeypatch.setattr(_http, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(_http, "_validate_bearer_upstream", check_upstream)
    app = _http.build_http_app(
        mcp_server.server, mcp_server.list_tools, allowed_hosts={"testserver"}
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:

        async def post(token: str) -> int:
            reply = await client.post(
                "/mcp/",
                content=b"{bad",
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
            )
            return reply.status_code

        assert [await post(TEST_BEARER) for _ in range(3)] == [400, 400, 400]
        assert checks == [TEST_BEARER]
        clock[0] += 31
        assert await post(TEST_BEARER) == 400
        assert checks == [TEST_BEARER] * 2

        # A refusal is never remembered as an acceptance, or the reverse.
        invalid = "mtl_" + "x" * 32
        assert [await post(invalid), await post(invalid)] == [401, 401]
        assert checks == [TEST_BEARER] * 2 + [invalid] * 2


@pytest.mark.parametrize(
    "api_url", ["http://mettle.example/api", "ftp://mettle.example/api", "mettle.sh"]
)
async def test_caller_keys_are_never_sent_over_an_unprotected_connection(
    api_url, monkeypatch
):
    monkeypatch.setenv("METTLE_API_URL", api_url)
    transport = httpx.MockTransport(
        lambda _: pytest.fail("the key must not leave this process")
    )
    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises(RuntimeError, match="https://"):
            await _http._validate_bearer_upstream(TEST_BEARER, client=client)


@pytest.mark.parametrize(
    ("status_code", "expected"), [(200, True), (401, False), (403, False)]
)
async def test_loopback_authority_may_use_plain_http(
    status_code, expected, monkeypatch
):
    monkeypatch.setenv("METTLE_API_URL", "http://127.0.0.1:8000/api/")
    seen: list[httpx.Request] = []

    def reply(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status_code)

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        valid = await _http._validate_bearer_upstream(TEST_BEARER, client=client)

    assert valid is expected
    assert seen[0].url == "http://127.0.0.1:8000/api/mettle/suites"
    assert seen[0].headers["authorization"] == f"Bearer {TEST_BEARER}"


async def test_rotating_invalid_bearers_share_a_global_authentication_budget(
    monkeypatch,
):
    monkeypatch.setenv(_http.REQUESTS_PER_MINUTE_ENV, "100")
    monkeypatch.setenv(_http.GLOBAL_REQUESTS_PER_MINUTE_ENV, "3")
    monkeypatch.setenv(_http.MAX_PRINCIPALS_ENV, "3")
    validator_calls = 0

    async def reject_bearer(_token: str) -> bool:
        nonlocal validator_calls
        validator_calls += 1
        return False

    app = _http.build_http_app(
        mcp_server.server,
        mcp_server.list_tools,
        bearer_validator=reject_bearer,
        allowed_hosts={"testserver"},
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        responses = []
        for index in range(5):
            responses.append(
                await client.post(
                    "/mcp/",
                    content=b"{}",
                    headers={
                        "Authorization": "Bearer mtl_" + str(index) * 32,
                        "Content-Type": "application/json",
                    },
                )
            )

    assert [response.status_code for response in responses] == [401, 401, 401, 429, 429]
    assert validator_calls == 3


# === bind guard ===


@pytest.mark.parametrize(
    "host", ["127.0.0.1", "localhost", "::1", "[::1]", "127.0.0.5", "LOCALHOST"]
)
def test_loopback_hosts_allowed(host, monkeypatch):
    monkeypatch.delenv(_http.ALLOW_INSECURE_ENV, raising=False)
    assert _http.is_loopback_host(host) is True
    _http.check_bind_allowed(host)  # must not raise


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "10.0.0.4", "example.com"])  # noqa: S104
def test_non_loopback_bind_refused_without_optin(host, monkeypatch):
    """The security assertion: no unauthenticated exposed bind by default."""
    monkeypatch.delenv(_http.ALLOW_INSECURE_ENV, raising=False)
    assert _http.is_loopback_host(host) is False
    with pytest.raises(RuntimeError, match=_http.ALLOW_INSECURE_ENV):
        _http.check_bind_allowed(host)


def test_non_loopback_bind_allowed_with_optin(monkeypatch):
    monkeypatch.setenv(_http.ALLOW_INSECURE_ENV, "true")
    monkeypatch.setenv(_http.ALLOWED_HOSTS_ENV, "mcp.example")
    _http.check_bind_allowed("0.0.0.0")  # noqa: S104 — the opted-in gateway case


def test_empty_bind_host_is_never_loopback(monkeypatch):
    monkeypatch.setenv(_http.ALLOW_INSECURE_ENV, "true")
    monkeypatch.setenv(_http.ALLOWED_HOSTS_ENV, "mcp.example")
    assert _http.is_loopback_host("") is False
    with pytest.raises(RuntimeError, match="empty MCP bind host"):
        _http.check_bind_allowed("")


@pytest.mark.parametrize("value", ["invalid", "0", "-1"])
def test_request_budget_environment_requires_a_positive_integer(value, monkeypatch):
    """Invalid budget input must stop startup rather than disable the limiter."""
    monkeypatch.setenv(_http.REQUESTS_PER_MINUTE_ENV, value)
    with pytest.raises(RuntimeError, match="must be a positive integer"):
        _http._positive_int_environment(_http.REQUESTS_PER_MINUTE_ENV, 60)


@pytest.mark.parametrize("host", ["user@example.com", "[malformed"])
def test_request_hostname_rejects_ambiguous_authority_values(host):
    """Credential-bearing or unparsable Host values are never normalized as trusted."""
    assert _http._request_hostname(host) is None


def test_host_policy_accepts_only_explicit_suffix_wildcards():
    assert _http._host_allowed("mcp.example.com", {"*.example.com"}) is True
    assert _http._host_allowed("example.com", {"*.example.com"}) is False


@pytest.mark.parametrize("value", ["", "false", "1", "yes", "TRUE "])
def test_optin_requires_exactly_true(value, monkeypatch):
    """Only "true" (case/space-insensitive) opts in — not any truthy-looking string."""
    monkeypatch.setenv(_http.ALLOW_INSECURE_ENV, value)
    expected = value.strip().lower() == "true"
    assert _http.insecure_bind_allowed() is expected


# === port resolution ===


def test_explicit_port_wins(monkeypatch):
    monkeypatch.setenv("PORT", "9999")
    assert _http.resolve_port(1234) == 1234


def test_port_env_used_when_flag_absent(monkeypatch):
    """Render/Smithery inject $PORT; the flag defaults to None so it is honored."""
    monkeypatch.setenv("PORT", "9999")
    assert _http.resolve_port(None) == 9999


def test_port_falls_back_to_default(monkeypatch):
    monkeypatch.delenv("PORT", raising=False)
    assert _http.resolve_port(None) == 8080


def test_blank_port_env_falls_back(monkeypatch):
    monkeypatch.setenv("PORT", "  ")
    assert _http.resolve_port(None) == 8080


def test_invalid_port_env_raises(monkeypatch):
    monkeypatch.setenv("PORT", "http")
    with pytest.raises(RuntimeError, match="invalid PORT"):
        _http.resolve_port(None)


# === CLI wiring ===


def test_cli_defaults_to_stdio():
    args = mcp_server.build_arg_parser().parse_args([])
    assert args.transport == "stdio"
    assert args.host == "127.0.0.1"
    assert args.port is None


def test_cli_http_args():
    args = mcp_server.build_arg_parser().parse_args(
        ["--transport", "http", "--host", "0.0.0.0", "--port", "9000"]  # noqa: S104
    )
    assert (args.transport, args.host, args.port) == ("http", "0.0.0.0", 9000)  # noqa: S104


def test_main_http_dispatches_to_run_http(monkeypatch):
    seen: dict[str, object] = {}

    def fake_run_http(server, host, port, tool_provider):
        seen.update(
            server=server,
            host=host,
            port=port,
            tool_provider=tool_provider,
        )

    monkeypatch.setattr(_http, "run_http", fake_run_http)
    mcp_server.main(["--transport", "http", "--port", "8123"])

    assert seen["server"] is mcp_server.server
    assert seen["host"] == "127.0.0.1"
    assert seen["port"] == 8123
    assert seen["tool_provider"] is mcp_server.list_tools


def test_main_stdio_does_not_touch_http(monkeypatch):
    """The stdio arm is unchanged: it runs the asyncio stdio server, nothing else."""
    called = {}

    def fake_asyncio_run(coro):
        called["ran"] = True
        coro.close()

    monkeypatch.setattr(mcp_server.asyncio, "run", fake_asyncio_run)
    monkeypatch.setattr(
        _http,
        "run_http",
        lambda *a, **k: pytest.fail("stdio arm must not enter the http path"),
    )
    mcp_server.main([])

    assert called["ran"] is True


@pytest.mark.parametrize("transport", ["stdio", "http"])
@pytest.mark.parametrize(
    ("address", "allowed"),
    [
        ("https://mettle.sh/api", True),
        ("http://127.0.0.1:8000/api", True),
        ("http://localhost:8000/api", True),
        ("http://mettle.sh/api", False),
        ("http://192.0.2.7:8000/api", False),
        ("http://127.0.0.1.example.com/api", False),
        ("mettle.sh/api", False),
        ("", False),
    ],
)
def test_main_never_sends_keys_unencrypted_to_another_computer(
    monkeypatch, capsys, transport, address, allowed
):
    started = []

    async def serve_stdio() -> None:
        started.append("stdio")

    monkeypatch.setattr(mcp_server, "API_URL", address)
    monkeypatch.setattr(mcp_server, "run_server", serve_stdio)
    monkeypatch.setattr(
        "mettle._http.run_http", lambda *_args, **_kwargs: started.append("http")
    )

    if allowed:
        mcp_server.main(["--transport", transport])
        assert started == [transport]
        return
    with pytest.raises(SystemExit) as stopped:
        mcp_server.main(["--transport", transport])
    assert stopped.value.code == 2
    assert started == []
    assert "METTLE_API_URL must use https://" in capsys.readouterr().err
