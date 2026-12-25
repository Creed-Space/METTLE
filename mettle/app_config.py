"""Pydantic Settings for METTLE standalone."""

from urllib.parse import parse_qs, urlparse

from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _validate_redis_tls_query(redis_url: str) -> None:
    """Reject URL query values that can override certificate verification."""
    query = parse_qs(urlparse(redis_url).query, keep_blank_values=True)
    certificate_requirements = query.get("ssl_cert_reqs", [])
    if certificate_requirements and (
        len(certificate_requirements) != 1
        or certificate_requirements[0].strip().lower()
        not in {"required", "cert_required"}
    ):
        raise ValueError("METTLE_REDIS_URL must require TLS certificate verification")
    hostname_checks = query.get("ssl_check_hostname", [])
    if hostname_checks and (
        len(hostname_checks) != 1 or hostname_checks[0].strip().lower() != "true"
    ):
        raise ValueError("METTLE_REDIS_URL must enable TLS hostname verification")


class MettleSettings(BaseSettings):
    environment: str = Field(default="development", description="Runtime environment")
    redis_url: str = Field(default="redis://localhost:6379", repr=False)
    redis_namespace: str = Field(
        default="mettle",
        pattern=r"^[A-Za-z0-9][A-Za-z0-9:_-]{0,63}$",
    )
    api_keys: str = Field(default="", repr=False)
    dev_mode: bool = False
    # The application's CORS policy is METTLE_ALLOWED_ORIGINS, enforced in
    # config.py. A host that sets only that one must still start.
    cors_origins: str = Field(
        default="*",
        validation_alias=AliasChoices("METTLE_CORS_ORIGINS", "METTLE_ALLOWED_ORIGINS"),
    )
    credential_issuance_enabled: bool = True
    vcp_signing_key: str = Field(default="", repr=False)
    vcp_signing_key_id: str = Field(
        default="mettle-vcp-v1",
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$",
    )
    vcp_verifying_keys: str = Field(
        default="",
        description="JSON object of verify-only key IDs to Ed25519 public PEM or ed25519+mldsa65 hybrid key values",
    )
    vcp_mldsa_signing_seed: str = Field(
        default="",
        repr=False,
        description=(
            "Optional 32-byte ML-DSA-65 seed (64 hex characters). When set, the "
            "active issuer key becomes Ed25519+ML-DSA-65 hybrid."
        ),
    )
    vcp_hybrid_signing_key_id: str = Field(
        default="",
        pattern=r"^(|[A-Za-z0-9][A-Za-z0-9._:-]{0,127})$",
        description="Key ID of the hybrid issuer key; must differ from the Ed25519 key ID.",
    )
    vcp_require_pq: bool = Field(
        default=False,
        description="Refuse Ed25519-only issuer keys when verifying credentials.",
    )
    model_config = SettingsConfigDict(
        env_prefix="METTLE_",
        env_file=".env",
        env_file_encoding="utf-8",
        # The project environment can contain many non-METTLE keys.
        # Ignore unknown keys so settings import remains stable.
        extra="ignore",
        # A rejected setting must not print the other settings beside it.
        hide_input_in_errors=True,
    )

    @property
    def is_production(self) -> bool:
        """Check if running outside explicit development or test environments."""
        return self.environment.strip().lower() not in {"development", "test"}

    @model_validator(mode="after")
    def validate_production_config(self) -> "MettleSettings":
        """Enforce fail-closed security settings outside development/test."""
        if self.is_production:
            if self.dev_mode:
                raise ValueError(
                    "METTLE_DEV_MODE cannot be enabled outside development/test"
                )
            origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
            if self.cors_origins.strip() == "*" or not origins:
                raise ValueError(
                    "METTLE_CORS_ORIGINS or METTLE_ALLOWED_ORIGINS must list "
                    "trusted origins in production"
                )
            if any(not origin.startswith("https://") for origin in origins):
                raise ValueError("METTLE_CORS_ORIGINS must use HTTPS in production")
            if not self.vcp_signing_key:
                raise ValueError("METTLE_VCP_SIGNING_KEY is required in production")
            if urlparse(self.redis_url).scheme != "rediss":
                raise ValueError("METTLE_REDIS_URL must use rediss TLS in production")
            _validate_redis_tls_query(self.redis_url)
        return self


settings = MettleSettings()
