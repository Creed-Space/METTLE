"""Tests for mettle/auth.py — API key bearer authentication."""

import hashlib
import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

from mettle.auth import AuthenticatedUser, require_authenticated_user


class TestRequireAuthenticatedUser:
    @pytest.mark.asyncio
    async def test_valid_api_key(self, monkeypatch):
        """Valid API key returns AuthenticatedUser."""
        monkeypatch.setenv("METTLE_API_KEYS", "key1,key2")
        monkeypatch.setenv("METTLE_DEV_MODE", "false")
        creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials="key1")
        result = await require_authenticated_user(creds)
        assert isinstance(result, AuthenticatedUser)
        assert result.user_id == f"key:{hashlib.sha256(b'key1').hexdigest()[:12]}"

    @pytest.mark.asyncio
    async def test_second_valid_key(self, monkeypatch):
        """Second key in comma-separated list also works."""
        monkeypatch.setenv("METTLE_API_KEYS", "key1,key2")
        monkeypatch.setenv("METTLE_DEV_MODE", "false")
        creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials="key2")
        result = await require_authenticated_user(creds)
        assert result.user_id == f"key:{hashlib.sha256(b'key2').hexdigest()[:12]}"

    @pytest.mark.asyncio
    async def test_invalid_key_raises_401(self, monkeypatch):
        """Invalid API key raises HTTPException with 401."""
        monkeypatch.setenv("METTLE_API_KEYS", "key1")
        monkeypatch.setenv("METTLE_DEV_MODE", "false")
        creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials="badkey")
        with pytest.raises(HTTPException) as exc_info:
            await require_authenticated_user(creds)
        assert exc_info.value.status_code == 401
        assert exc_info.value.detail == "Invalid API key"

    @pytest.mark.asyncio
    async def test_dev_mode_bypass(self, monkeypatch):
        """Dev mode allows any key through."""
        monkeypatch.setenv("METTLE_API_KEYS", "")
        monkeypatch.setenv("METTLE_DEV_MODE", "true")
        creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials="anything")
        result = await require_authenticated_user(creds)
        assert isinstance(result, AuthenticatedUser)
        assert result.user_id == f"key:{hashlib.sha256(b'anything').hexdigest()[:12]}"

    @pytest.mark.asyncio
    async def test_dev_mode_cannot_bypass_production_auth(self, monkeypatch):
        """Production ignores an accidentally enabled development bypass."""
        monkeypatch.setenv("METTLE_API_KEYS", "")
        monkeypatch.setenv("METTLE_DEV_MODE", "true")
        monkeypatch.setenv("METTLE_ENVIRONMENT", "production")
        creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials="anything")

        with pytest.raises(HTTPException) as exc_info:
            await require_authenticated_user(creds)

        assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    @pytest.mark.parametrize("environment", ["staging", "prod", "Production ", ""])
    async def test_dev_mode_needs_a_named_development_environment(
        self, monkeypatch, environment
    ):
        """An unrecognised environment name is treated as production."""
        monkeypatch.setenv("METTLE_API_KEYS", "")
        monkeypatch.setenv("METTLE_DEV_MODE", "true")
        monkeypatch.setenv("METTLE_ENVIRONMENT", environment)
        creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials="anything")

        with pytest.raises(HTTPException) as exc_info:
            await require_authenticated_user(creds)

        assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_non_ascii_key_is_refused_not_a_server_error(self, monkeypatch):
        """A malformed header is a 401, and a configured one still matches."""
        monkeypatch.setenv("METTLE_API_KEYS", "key1,cl\u00e9-valide")
        monkeypatch.setenv("METTLE_DEV_MODE", "false")
        with pytest.raises(HTTPException) as exc_info:
            await require_authenticated_user(
                HTTPAuthorizationCredentials(scheme="Bearer", credentials="cl\u00e9")
            )
        assert exc_info.value.status_code == 401
        user = await require_authenticated_user(
            HTTPAuthorizationCredentials(scheme="Bearer", credentials="cl\u00e9-valide")
        )
        assert user.user_id.startswith("key:")

    @pytest.mark.asyncio
    async def test_empty_api_keys_rejects(self, monkeypatch):
        """Empty METTLE_API_KEYS with dev mode off rejects all keys."""
        monkeypatch.setenv("METTLE_API_KEYS", "")
        monkeypatch.setenv("METTLE_DEV_MODE", "false")
        creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials="anykey")
        with pytest.raises(HTTPException) as exc_info:
            await require_authenticated_user(creds)
        assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_no_env_vars_rejects(self, monkeypatch):
        """Missing env vars default to rejecting."""
        monkeypatch.delenv("METTLE_API_KEYS", raising=False)
        monkeypatch.delenv("METTLE_DEV_MODE", raising=False)
        creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials="anykey")
        with pytest.raises(HTTPException) as exc_info:
            await require_authenticated_user(creds)
        assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_user_id_uses_non_secret_fingerprint(self, monkeypatch):
        """User IDs use a one-way key fingerprint rather than a secret prefix."""
        monkeypatch.setenv("METTLE_API_KEYS", "abcdefghijklmnop")
        monkeypatch.setenv("METTLE_DEV_MODE", "false")
        creds = HTTPAuthorizationCredentials(
            scheme="Bearer", credentials="abcdefghijklmnop"
        )
        result = await require_authenticated_user(creds)
        expected = hashlib.sha256(b"abcdefghijklmnop").hexdigest()[:12]
        assert result.user_id == f"key:{expected}"


class TestAuthenticatedUserModel:
    def test_model_fields(self):
        """AuthenticatedUser has expected fields."""
        user = AuthenticatedUser(user_id="test-user")
        assert user.user_id == "test-user"
