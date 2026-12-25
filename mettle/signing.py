"""Ed25519 signing for VCP attestations.

Loads a signing key from METTLE_VCP_SIGNING_KEY env var (PEM format)
or generates an ephemeral key pair in dev mode.

Post-quantum (Ed25519+ML-DSA-65 hybrid) issuance is key-gated. When
METTLE_VCP_MLDSA_SIGNING_SEED holds a 32-byte ML-DSA-65 seed (64 hex characters),
the active issuer key becomes the hybrid of the Ed25519 key and that seed, under
its own METTLE_VCP_HYBRID_SIGNING_KEY_ID (which must differ from the Ed25519 key
ID). The Ed25519 key then stays published as a verify-only key so credentials it
signed keep verifying. Hybrid signatures are tagged ``ed25519+mldsa65:`` and both
halves must verify. METTLE_VCP_VERIFYING_KEYS values may be Ed25519 PEM or tagged
``ed25519+mldsa65:<base64>`` hybrid public keys. METTLE_VCP_REQUIRE_PQ=true makes
issuer verification refuse Ed25519-only keys. With no seed configured, every
output is byte-identical to the Ed25519-only issuer.

Requires: pip install cryptography
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import os
import re
from typing import Any

from mettle.pq import (
    HYBRID_ALGORITHM,
    HYBRID_PREFIX,
    HYBRID_SIGNATURE_LEN,
    HybridPrivateKey,
    decode_hybrid_public_key,
    is_hybrid_key,
    load_mldsa65_seed,
    verify_hybrid,
)
from mettle.protocol import (
    SUPPORTED_CREDENTIAL_SCHEMA_VERSIONS,
    SUPPORTED_SUITE_POLICY_VERSIONS,
)

logger = logging.getLogger(__name__)

# Module-level state
_private_key: Any = None
_public_key: Any = None
_key_id: str = "mettle-vcp-v1"
_initialized: bool = False
# Hybrid (Ed25519+ML-DSA-65) issuer state; None unless a seed is configured.
_hybrid_private_key: Any = None
_ed25519_key_id: str | None = None
KEY_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")


def init_signing() -> bool:
    """Initialize the Ed25519 signing key.

    Loads from METTLE_VCP_SIGNING_KEY env var (PEM) or generates ephemeral key.

    Returns:
        True if signing is available, False otherwise.
    """
    global _private_key, _public_key, _key_id, _initialized
    global _hybrid_private_key, _ed25519_key_id

    _private_key = None
    _public_key = None
    _key_id = "mettle-vcp-v1"
    _hybrid_private_key = None
    _ed25519_key_id = None

    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives.serialization import (
            load_pem_private_key,
        )
    except ImportError:
        logger.warning(
            "cryptography package not installed. VCP attestation signing disabled. "
            "Install with: pip install cryptography"
        )
        _initialized = True
        return False

    # Try settings first (.env support), fall back to raw env var
    pem_key = None
    configured_key_id = os.environ.get("METTLE_VCP_SIGNING_KEY_ID")
    environment = os.environ.get("METTLE_ENVIRONMENT")
    dev_mode = (os.environ.get("METTLE_DEV_MODE") or "false").lower() == "true"
    try:
        from mettle.app_config import settings

        pem_key = settings.vcp_signing_key or None
        configured_key_id = configured_key_id or getattr(
            settings, "vcp_signing_key_id", None
        )
        if environment is None:
            environment = getattr(settings, "environment", None)
        dev_mode = getattr(settings, "dev_mode", False) or dev_mode
    except Exception as settings_error:
        logger.debug(
            "Mettle settings unavailable for VCP signing key lookup: %s",
            type(settings_error).__name__,
        )
    # Set but blank counts as hosted, as it does in config.py.
    env_name = ("development" if environment is None else environment).strip().lower()
    if env_name not in {"development", "test"}:
        dev_mode = False
    if not pem_key:
        pem_key = os.environ.get("METTLE_VCP_SIGNING_KEY")
    configured_key_id = configured_key_id or "mettle-vcp-v1"
    if KEY_ID_PATTERN.fullmatch(configured_key_id) is None:
        logger.error("METTLE_VCP_SIGNING_KEY_ID is invalid")
        _initialized = True
        return False
    _key_id = configured_key_id

    if pem_key:
        try:
            loaded_key = load_pem_private_key(pem_key.encode(), password=None)
            if not isinstance(loaded_key, Ed25519PrivateKey):
                raise ValueError("VCP signing key must use Ed25519")
            _private_key = loaded_key
            _public_key = _private_key.public_key()
            logger.info("VCP signing key loaded from METTLE_VCP_SIGNING_KEY")
        except Exception:
            logger.error("Failed to load METTLE_VCP_SIGNING_KEY", exc_info=True)
            _initialized = True
            return False
    else:
        if not dev_mode:
            logger.error(
                "METTLE_VCP_SIGNING_KEY is required outside explicit development mode"
            )
            _initialized = True
            return False
        # Ephemeral keys are suitable only for explicit development sessions.
        _private_key = Ed25519PrivateKey.generate()
        _public_key = _private_key.public_key()
        logger.info(
            "Generated ephemeral Ed25519 key for VCP attestation signing (dev mode)"
        )

    if not _init_hybrid():
        _private_key = None
        _public_key = None
        _initialized = True
        return False
    _initialized = True
    return True


def _hybrid_setting(name: str, env_name: str) -> str:
    value = os.environ.get(env_name, "")
    if value:
        return value
    try:
        from mettle.app_config import settings

        return str(getattr(settings, name, "") or "")
    except Exception as settings_error:
        logger.debug(
            "Mettle hybrid signing settings unavailable: %s",
            type(settings_error).__name__,
        )
        return ""


def _init_hybrid() -> bool:
    """Activate the hybrid issuer key when, and only when, a seed is configured."""
    global _hybrid_private_key, _ed25519_key_id, _key_id

    seed_hex = _hybrid_setting(
        "vcp_mldsa_signing_seed", "METTLE_VCP_MLDSA_SIGNING_SEED"
    )
    if not seed_hex:
        return True
    hybrid_key_id = _hybrid_setting(
        "vcp_hybrid_signing_key_id", "METTLE_VCP_HYBRID_SIGNING_KEY_ID"
    )
    if (
        not hybrid_key_id
        or KEY_ID_PATTERN.fullmatch(hybrid_key_id) is None
        or hybrid_key_id == _key_id
    ):
        logger.error(
            "METTLE_VCP_HYBRID_SIGNING_KEY_ID must be a valid key ID that differs "
            "from METTLE_VCP_SIGNING_KEY_ID"
        )
        return False
    try:
        _hybrid_private_key = HybridPrivateKey(
            _private_key, load_mldsa65_seed(seed_hex)
        )
    except Exception:
        logger.error("Failed to load METTLE_VCP_MLDSA_SIGNING_SEED", exc_info=False)
        _hybrid_private_key = None
        return False
    _ed25519_key_id = _key_id
    _key_id = hybrid_key_id
    logger.info("Hybrid Ed25519+ML-DSA-65 VCP issuer key active")
    return True


def is_hybrid_active() -> bool:
    """Return True when the active issuer key is Ed25519+ML-DSA-65."""
    if not _initialized:
        init_signing()
    return _hybrid_private_key is not None


def active_algorithm() -> str:
    """Algorithm name of the active issuer key."""
    return HYBRID_ALGORITHM if is_hybrid_active() else "Ed25519"


def signature_prefix() -> str:
    """Tag that prefixes the active issuer's credential signatures."""
    return HYBRID_PREFIX if is_hybrid_active() else "ed25519"


def require_pq_enabled() -> bool:
    """Return True when issuer verification must refuse Ed25519-only keys."""
    value = os.environ.get("METTLE_VCP_REQUIRE_PQ", "")
    if not value:
        try:
            from mettle.app_config import settings

            return bool(getattr(settings, "vcp_require_pq", False))
        except Exception as exc:
            if isinstance(exc, ModuleNotFoundError) and exc.name == "pydantic_settings":
                # The packaged CLI ships without the server's settings. There is
                # nothing to read, and this requirement is opt-in.
                return False
            logger.error(
                "METTLE settings could not be read (%s), so Ed25519-only keys are "
                "refused; set METTLE_VCP_REQUIRE_PQ to true or false",
                type(exc).__name__,
            )
            return True
    flag = value.strip().lower()
    if flag in {"0", "false", "f", "no", "n", "off"}:
        return False
    if flag not in {"1", "true", "t", "yes", "y", "on"}:
        logger.error("METTLE_VCP_REQUIRE_PQ is not true or false; treating it as true")
    return True


def sign_attestation(data: bytes) -> str:
    """Sign data with the Ed25519 private key.

    Args:
        data: Bytes to sign.

    Returns:
        Base64-encoded signature string.

    Raises:
        RuntimeError: If signing is not initialized or unavailable.
    """
    if not _initialized:
        init_signing()

    if _private_key is None:
        raise RuntimeError("VCP attestation signing not available")

    if _hybrid_private_key is not None:
        signature = _hybrid_private_key.sign(data)
    else:
        signature = _private_key.sign(data)
    return base64.b64encode(signature).decode("ascii")


def sign_attestation_tagged(data: bytes) -> str:
    """Sign data and return ``<prefix>:<base64>`` for the active issuer key."""
    signature = sign_attestation(data)
    return f"{signature_prefix()}:{signature}"


def get_public_key_pem() -> str | None:
    """Get the public key in PEM format for trust config discovery.

    Returns:
        PEM-encoded public key string, or None if signing unavailable.
    """
    if not _initialized:
        init_signing()

    if _public_key is None:
        return None

    pem: str | None = None
    try:
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

        pem = _public_key.public_bytes(
            Encoding.PEM, PublicFormat.SubjectPublicKeyInfo
        ).decode("ascii")
    except Exception as exc:
        logger.debug("Failed to serialize VCP public key: %s", type(exc).__name__)
    return pem


def get_active_public_key() -> str | None:
    """Return the active issuer key: Ed25519 PEM or tagged hybrid key."""
    if not _initialized:
        init_signing()
    if _hybrid_private_key is not None:
        return str(_hybrid_private_key.public_key_tagged())
    return get_public_key_pem()


def _key_entry(key_id: str, public_key: str) -> dict[str, Any]:
    status_value = "active" if key_id == _key_id else "verify-only"
    if is_hybrid_key(public_key):
        return {
            "key_id": key_id,
            "algorithm": HYBRID_ALGORITHM,
            "public_key": public_key,
            "public_key_pem": None,
            "status": status_value,
        }
    return {
        "key_id": key_id,
        "algorithm": "Ed25519",
        "public_key_pem": public_key,
        "status": status_value,
    }


def get_public_key_info() -> dict[str, Any]:
    """Get public key info for the .well-known endpoint.

    Returns:
        Dict with key_id, algorithm, and public key (PEM).
    """
    pem = get_public_key_pem()
    keyring = get_public_keyring()
    if _hybrid_private_key is not None:
        active_key = get_active_public_key()
        return {
            "key_id": _key_id,
            "algorithm": HYBRID_ALGORITHM,
            "public_key": active_key,
            "public_key_pem": None,
            "available": active_key is not None,
            "status": "active" if active_key is not None else "unavailable",
            "credential_schema_versions": sorted(SUPPORTED_CREDENTIAL_SCHEMA_VERSIONS),
            "suite_policy_versions": sorted(SUPPORTED_SUITE_POLICY_VERSIONS),
            "keys": [
                _key_entry(key_id, public_key)
                for key_id, public_key in sorted(keyring.items())
            ],
        }
    return {
        "key_id": _key_id,
        "algorithm": "Ed25519",
        "public_key_pem": pem,
        "available": pem is not None,
        "status": "active" if pem is not None else "unavailable",
        "credential_schema_versions": sorted(SUPPORTED_CREDENTIAL_SCHEMA_VERSIONS),
        "suite_policy_versions": sorted(SUPPORTED_SUITE_POLICY_VERSIONS),
        "keys": [
            _key_entry(key_id, public_key)
            for key_id, public_key in sorted(keyring.items())
        ],
    }


_keyring_cache_key: tuple[str, str | None, str] | None = None
_keyring_cache_value: dict[str, str] | None = None


def get_public_keyring() -> dict[str, str]:
    """Return the active key plus configured verify-only rotation keys."""
    global _keyring_cache_key, _keyring_cache_value
    active_pem = get_active_public_key()
    raw = os.environ.get("METTLE_VCP_VERIFYING_KEYS", "")
    try:
        from mettle.app_config import settings

        raw = raw or getattr(settings, "vcp_verifying_keys", "")
    except Exception as settings_error:
        logger.debug(
            "Mettle verifying-key settings unavailable: %s",
            type(settings_error).__name__,
        )

    cache_key = (_key_id, active_pem, raw)
    if _keyring_cache_key == cache_key and _keyring_cache_value is not None:
        return dict(_keyring_cache_value)

    keyring: dict[str, str] = {}
    if raw:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError("METTLE_VCP_VERIFYING_KEYS must be valid JSON") from exc
        if not isinstance(parsed, dict):
            raise RuntimeError("METTLE_VCP_VERIFYING_KEYS must be a JSON object")
        for key_id, public_key_pem in parsed.items():
            if (
                not isinstance(key_id, str)
                or KEY_ID_PATTERN.fullmatch(key_id) is None
                or not isinstance(public_key_pem, str)
                or not public_key_pem
            ):
                raise RuntimeError(
                    "METTLE_VCP_VERIFYING_KEYS contains an invalid entry"
                )
            if is_hybrid_key(public_key_pem):
                try:
                    decode_hybrid_public_key(public_key_pem)
                except ValueError as exc:
                    raise RuntimeError(
                        f"METTLE_VCP_VERIFYING_KEYS key {key_id!r} is not a valid "
                        f"{HYBRID_ALGORITHM} key"
                    ) from exc
            elif not _is_ed25519_public_key(public_key_pem):
                raise RuntimeError(
                    f"METTLE_VCP_VERIFYING_KEYS key {key_id!r} is not Ed25519"
                )
            keyring[key_id] = public_key_pem
    if _hybrid_private_key is not None and _ed25519_key_id is not None:
        # The Ed25519 key that signed earlier credentials stays verify-only.
        classic_pem = get_public_key_pem()
        configured_classic = keyring.get(_ed25519_key_id)
        if classic_pem is not None:
            if configured_classic is not None and configured_classic != classic_pem:
                raise RuntimeError(
                    "Ed25519 signing key ID conflicts with verify-only keyring"
                )
            keyring[_ed25519_key_id] = classic_pem
    if active_pem is not None:
        configured_active = keyring.get(_key_id)
        if configured_active is not None and configured_active != active_pem:
            raise RuntimeError(
                "Active signing key ID conflicts with verify-only keyring"
            )
        keyring[_key_id] = active_pem
    _keyring_cache_key = cache_key
    _keyring_cache_value = dict(keyring)
    return keyring


def _is_ed25519_public_key(public_key_pem: str) -> bool:
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        from cryptography.hazmat.primitives.serialization import load_pem_public_key

        return isinstance(
            load_pem_public_key(public_key_pem.encode("ascii")), Ed25519PublicKey
        )
    except (ImportError, TypeError, ValueError, UnicodeEncodeError):
        return False


def is_available() -> bool:
    """Check if signing is initialized and available."""
    if not _initialized:
        init_signing()
    return _private_key is not None


def verify_tagged_signature(
    public_key: object,
    data: object,
    tagged_signature: object,
    *,
    require_pq: bool | None = None,
) -> bool:
    """Verify an ``ed25519:`` or ``ed25519+mldsa65:`` signature for one key.

    The tag must match the trusted key's algorithm: there is no cross-algorithm
    or partial (one-half) acceptance.
    """
    if not isinstance(public_key, str) or not isinstance(tagged_signature, str):
        return False
    prefix = HYBRID_PREFIX if is_hybrid_key(public_key) else "ed25519"
    if not tagged_signature.startswith(prefix + ":"):
        return False
    return verify_signature(
        public_key,
        data,
        tagged_signature[len(prefix) + 1 :],
        require_pq=require_pq_enabled() if require_pq is None else require_pq,
    )


def verify_signature(
    public_key_pem: object,
    data: object,
    signature_b64: object,
    *,
    require_pq: bool = False,
) -> bool:
    """Verify a base64 signature against data using a trusted public key.

    An Ed25519 PEM key accepts only a 64-byte Ed25519 signature. A tagged
    ``ed25519+mldsa65:`` key accepts only a 3373-byte hybrid signature whose
    Ed25519 and ML-DSA-65 halves both verify. ``require_pq`` refuses Ed25519
    keys. Returns True if the signature is valid, False otherwise.
    """
    if (
        not isinstance(public_key_pem, str)
        or not isinstance(data, bytes)
        or not isinstance(signature_b64, str)
    ):
        return False
    if is_hybrid_key(public_key_pem):
        try:
            raw_key = decode_hybrid_public_key(public_key_pem)
            signature = base64.b64decode(signature_b64, validate=True)
        except (binascii.Error, ValueError):
            return False
        if len(signature) != HYBRID_SIGNATURE_LEN:
            return False
        return verify_hybrid(raw_key, data, signature)
    if require_pq:
        return False

    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        from cryptography.hazmat.primitives.serialization import load_pem_public_key
    except ImportError:
        return False

    try:
        public_key = load_pem_public_key(public_key_pem.encode("ascii"))
        if not isinstance(public_key, Ed25519PublicKey):
            logger.debug("Public key is not Ed25519: %s", type(public_key).__name__)
            return False
        signature = base64.b64decode(signature_b64, validate=True)
        if len(signature) != 64:
            return False
        public_key.verify(signature, data)
        return True
    except InvalidSignature:
        return False
    except (AttributeError, binascii.Error, UnicodeError, ValueError, TypeError) as e:
        logger.debug("Signature verification error: %s", type(e).__name__)
        return False
