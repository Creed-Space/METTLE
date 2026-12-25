"""Tests for mettle/app_config.py — Pydantic Settings."""

from typing import Any, cast

import pytest

from mettle.app_config import MettleSettings

MettleSettingsFactory = cast(Any, MettleSettings)


class TestMettleSettings:
    def test_default_settings(self, monkeypatch, tmp_path):
        """Default settings have expected values when no env vars or .env file."""
        # Clear any env vars set by conftest or other tests
        for key in [
            "METTLE_DEV_MODE",
            "METTLE_REDIS_URL",
            "METTLE_REDIS_NAMESPACE",
            "METTLE_API_KEYS",
            "METTLE_CORS_ORIGINS",
            "METTLE_VCP_SIGNING_KEY",
            "METTLE_VCP_SIGNING_KEY_ID",
            "METTLE_SECRET_KEY",
            "METTLE_ADMIN_API_KEY",
        ]:
            monkeypatch.delenv(key, raising=False)
        # Point env_file to a nonexistent path so pydantic-settings won't read .env
        s = MettleSettingsFactory(_env_file=str(tmp_path / "nonexistent.env"))
        assert s.dev_mode is False
        assert s.redis_url == "redis://localhost:6379"
        assert s.redis_namespace == "mettle"
        assert s.vcp_signing_key == ""
        assert s.vcp_signing_key_id == "mettle-vcp-v1"
        assert s.api_keys == ""
        assert s.cors_origins == "*"

    def test_env_prefix(self):
        """Settings use METTLE_ env prefix."""
        assert MettleSettings.model_config["env_prefix"] == "METTLE_"

    def test_custom_values(self, monkeypatch):
        """Settings can be overridden via env vars."""
        monkeypatch.setenv("METTLE_DEV_MODE", "true")
        monkeypatch.setenv("METTLE_REDIS_URL", "redis://custom:1234")
        monkeypatch.setenv("METTLE_REDIS_NAMESPACE", "mettle-staging")
        monkeypatch.setenv("METTLE_API_KEYS", "k1,k2")
        monkeypatch.setenv("METTLE_CORS_ORIGINS", "http://localhost:3000")
        monkeypatch.setenv("METTLE_VCP_SIGNING_KEY", "test-key")
        monkeypatch.setenv("METTLE_VCP_SIGNING_KEY_ID", "mettle-vcp-2026-02")
        s = MettleSettings()
        assert s.dev_mode is True
        assert s.redis_url == "redis://custom:1234"
        assert s.redis_namespace == "mettle-staging"
        assert s.api_keys == "k1,k2"
        assert s.cors_origins == "http://localhost:3000"
        assert s.vcp_signing_key == "test-key"
        assert s.vcp_signing_key_id == "mettle-vcp-2026-02"


_PRODUCTION = {
    "METTLE_ENVIRONMENT": "production",
    "METTLE_ALLOWED_ORIGINS": "https://mettle.sh",
    "METTLE_VCP_SIGNING_KEY": "test-pem",
    "METTLE_REDIS_URL": "rediss://redis.example/mettle",
}


class TestProductionValidation:
    """Suite settings fail closed anywhere that is not development or test."""

    @staticmethod
    def _load(monkeypatch, tmp_path, **overrides):
        for key in ("METTLE_DEV_MODE", "METTLE_CORS_ORIGINS"):
            monkeypatch.delenv(key, raising=False)
        for key, value in {**_PRODUCTION, **overrides}.items():
            monkeypatch.setenv(key, value)
        return MettleSettingsFactory(_env_file=str(tmp_path / "nonexistent.env"))

    def test_starts_with_only_the_documented_origin_setting(
        self, monkeypatch, tmp_path
    ):
        """A host that never heard of METTLE_CORS_ORIGINS must still start."""
        settings = self._load(monkeypatch, tmp_path)
        assert settings.is_production is True
        assert settings.cors_origins == "https://mettle.sh"

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"METTLE_ALLOWED_ORIGINS": "*"}, "trusted origins"),
            ({"METTLE_CORS_ORIGINS": "*"}, "trusted origins"),
            ({"METTLE_CORS_ORIGINS": "http://mettle.sh"}, "HTTPS"),
            ({"METTLE_DEV_MODE": "true"}, "DEV_MODE"),
            ({"METTLE_VCP_SIGNING_KEY": ""}, "VCP_SIGNING_KEY"),
            ({"METTLE_REDIS_URL": "redis://redis.example/mettle"}, "rediss"),
            (
                {"METTLE_REDIS_URL": "rediss://r.example/0?ssl_cert_reqs=none"},
                "certificate verification",
            ),
            (
                {"METTLE_REDIS_URL": "rediss://r.example/0?ssl_check_hostname=false"},
                "hostname verification",
            ),
        ],
    )
    def test_insecure_settings_are_rejected(
        self, monkeypatch, tmp_path, overrides, message
    ):
        with pytest.raises(ValueError, match=message):
            self._load(monkeypatch, tmp_path, **overrides)

    @pytest.mark.parametrize("environment", ["staging", "prod", " Production "])
    def test_an_unknown_environment_counts_as_production(
        self, monkeypatch, tmp_path, environment
    ):
        with pytest.raises(ValueError, match="DEV_MODE"):
            self._load(
                monkeypatch,
                tmp_path,
                METTLE_ENVIRONMENT=environment,
                METTLE_DEV_MODE="true",
            )
