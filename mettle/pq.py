"""Hybrid Ed25519+ML-DSA-65 signatures (``creed-hybrid-sig-v1``) for METTLE.

* Algorithm name ``Ed25519+ML-DSA-65``; tagged values are
  ``ed25519+mldsa65:<base64>``.
* Public key = Ed25519 (32 bytes) || ML-DSA-65 (1952 bytes) = 1984 bytes.
* Signature = Ed25519 (64 bytes) || ML-DSA-65 (3309 bytes) = 3373 bytes, both
  over the same message bytes; pure ML-DSA (FIPS 204) with an empty context.
* Valid only when both halves verify. Wrong lengths are invalid; there is no
  fallback to either half.
* An ML-DSA-65 private key is its 32-byte FIPS 204 seed.

Nothing here runs unless a hybrid key is configured or presented, so
Ed25519-only deployments behave exactly as before. ``cryptography`` provides
ML-DSA-65 in its ``mldsa`` module (verified with the pinned 50.0.1 wheels); on a
build without it every hybrid verification fails closed.
"""

from __future__ import annotations

import base64
import binascii
from typing import Any

# ``cryptography`` is imported inside each function so that importing this
# module (and the API models that read its constants) never requires it.

HYBRID_ALGORITHM = "Ed25519+ML-DSA-65"
HYBRID_PREFIX = "ed25519+mldsa65"
HYBRID_TAG = HYBRID_PREFIX + ":"
ED25519_PUBLIC_KEY_LEN = 32
ED25519_SIGNATURE_LEN = 64
MLDSA65_PUBLIC_KEY_LEN = 1952
MLDSA65_SIGNATURE_LEN = 3309
MLDSA65_SEED_LEN = 32
HYBRID_PUBLIC_KEY_LEN = ED25519_PUBLIC_KEY_LEN + MLDSA65_PUBLIC_KEY_LEN
HYBRID_SIGNATURE_LEN = ED25519_SIGNATURE_LEN + MLDSA65_SIGNATURE_LEN
# Base64 length of a hybrid signature (3373 bytes -> 4500 characters).
HYBRID_SIGNATURE_B64_LEN = 4 * ((HYBRID_SIGNATURE_LEN + 2) // 3)


class HybridUnavailableError(RuntimeError):
    """The installed ``cryptography`` cannot provide ML-DSA-65."""


def is_hybrid_key(value: object) -> bool:
    """Return True for a tagged ``ed25519+mldsa65:`` public-key string."""
    return isinstance(value, str) and value.startswith(HYBRID_TAG)


def _mldsa() -> Any:
    try:
        from cryptography.hazmat.primitives.asymmetric import mldsa
    except ImportError:
        return None
    return mldsa


def decode_hybrid_public_key(value: object) -> bytes:
    """Decode ``ed25519+mldsa65:<base64>`` into exactly 1984 raw bytes."""
    if not is_hybrid_key(value):
        raise ValueError("Hybrid public key must be ed25519+mldsa65:<base64>")
    assert isinstance(value, str)
    try:
        raw = base64.b64decode(value[len(HYBRID_TAG) :], validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Hybrid public key is not valid base64") from exc
    if len(raw) != HYBRID_PUBLIC_KEY_LEN:
        raise ValueError(f"Hybrid public key must be {HYBRID_PUBLIC_KEY_LEN} bytes")
    return raw


def encode_hybrid_public_key(raw: bytes) -> str:
    """Encode 1984 raw bytes as ``ed25519+mldsa65:<base64>``."""
    if not isinstance(raw, bytes) or len(raw) != HYBRID_PUBLIC_KEY_LEN:
        raise ValueError(f"Hybrid public key must be {HYBRID_PUBLIC_KEY_LEN} bytes")
    return HYBRID_TAG + base64.b64encode(raw).decode("ascii")


def verify_hybrid(public_key: bytes, message: bytes, signature: bytes) -> bool:
    """Return True only when both the Ed25519 and ML-DSA-65 halves verify."""
    if (
        not isinstance(public_key, bytes)
        or not isinstance(message, bytes)
        or not isinstance(signature, bytes)
        or len(public_key) != HYBRID_PUBLIC_KEY_LEN
        or len(signature) != HYBRID_SIGNATURE_LEN
    ):
        return False
    mldsa = _mldsa()
    if mldsa is None:
        return False
    from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    classical_valid = True
    try:
        Ed25519PublicKey.from_public_bytes(public_key[:ED25519_PUBLIC_KEY_LEN]).verify(
            signature[:ED25519_SIGNATURE_LEN], message
        )
    except (InvalidSignature, ValueError):
        classical_valid = False
    pq_valid = True
    try:
        mldsa.MLDSA65PublicKey.from_public_bytes(
            public_key[ED25519_PUBLIC_KEY_LEN:]
        ).verify(signature[ED25519_SIGNATURE_LEN:], message)
    except (InvalidSignature, UnsupportedAlgorithm, ValueError):
        pq_valid = False
    return classical_valid and pq_valid


class HybridPublicKey:
    """Verifier with the ``cryptography`` public-key ``verify`` contract."""

    def __init__(self, raw: bytes) -> None:
        if len(raw) != HYBRID_PUBLIC_KEY_LEN:
            raise ValueError("Hybrid public key has the wrong length")
        self.raw = raw

    def verify(self, signature: bytes, message: bytes) -> None:
        from cryptography.exceptions import InvalidSignature

        if not verify_hybrid(self.raw, message, signature):
            raise InvalidSignature


def load_mldsa65_seed(value: str) -> bytes:
    """Parse a 32-byte ML-DSA-65 seed written as 64 hexadecimal characters."""
    text = value.strip()
    if len(text) != MLDSA65_SEED_LEN * 2:
        raise ValueError("ML-DSA-65 seed must be 64 hexadecimal characters")
    try:
        return bytes.fromhex(text)
    except ValueError as exc:
        raise ValueError("ML-DSA-65 seed must be 64 hexadecimal characters") from exc


class HybridPrivateKey:
    """Ed25519 private key paired with an ML-DSA-65 seed; signs both halves."""

    def __init__(self, ed25519_private_key: Any, mldsa65_seed: bytes) -> None:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,
        )

        if not isinstance(ed25519_private_key, Ed25519PrivateKey):
            raise TypeError("Hybrid signing needs an Ed25519 private key")
        if not isinstance(mldsa65_seed, bytes) or len(mldsa65_seed) != MLDSA65_SEED_LEN:
            raise ValueError("ML-DSA-65 seed must be exactly 32 bytes")
        mldsa = _mldsa()
        if mldsa is None:
            raise HybridUnavailableError("cryptography has no ML-DSA support")
        try:
            self._pq = mldsa.MLDSA65PrivateKey.from_seed_bytes(mldsa65_seed)
        except Exception as exc:
            raise HybridUnavailableError("ML-DSA-65 is unavailable") from exc
        self._ed = ed25519_private_key

    def public_key_bytes(self) -> bytes:
        return bytes(
            self._ed.public_key().public_bytes_raw()
            + self._pq.public_key().public_bytes_raw()
        )

    def public_key_tagged(self) -> str:
        return encode_hybrid_public_key(self.public_key_bytes())

    def sign(self, message: bytes) -> bytes:
        signature = bytes(self._ed.sign(message) + self._pq.sign(message))
        if len(signature) != HYBRID_SIGNATURE_LEN:
            raise HybridUnavailableError("Hybrid signature has an unexpected length")
        return signature
