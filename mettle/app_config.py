"""Pydantic Settings for METTLE standalone."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class MettleSettings(BaseSettings):
    redis_url: str = Field(default="redis://localhost:6379", repr=False)
    redis_namespace: str = Field(
        default="mettle",
        pattern=r"^[A-Za-z0-9][A-Za-z0-9:_-]{0,63}$",
    )
    api_keys: str = Field(default="", repr=False)
    dev_mode: bool = False
    cors_origins: str = "*"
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
    )


settings = MettleSettings()
