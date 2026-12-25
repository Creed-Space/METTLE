"""Simple API key bearer authentication for METTLE standalone."""

import hashlib
import logging
import os
import secrets

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

logger = logging.getLogger(__name__)
security = HTTPBearer(auto_error=False)


class AuthenticatedUser(BaseModel):
    user_id: str


def is_configured_api_key(api_key: str | None) -> bool:
    """Return whether ``api_key`` matches one of the configured ``METTLE_API_KEYS``."""
    if not api_key:
        return False
    valid_keys = [
        key.strip()
        for key in os.getenv("METTLE_API_KEYS", "").split(",")
        if key.strip()
    ]
    # Compare bytes: compare_digest raises on non-ASCII text, which would turn a
    # malformed header into a server error.
    presented = api_key.encode("utf-8")
    return any(
        secrets.compare_digest(presented, key.encode("utf-8")) for key in valid_keys
    )


async def require_authenticated_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> AuthenticatedUser:
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
        )

    api_key = credentials.credentials
    environment = os.getenv("METTLE_ENVIRONMENT", "development").strip().lower()
    dev_mode = os.getenv(
        "METTLE_DEV_MODE", "false"
    ).lower() == "true" and environment in {"development", "test"}
    valid = dev_mode or is_configured_api_key(api_key)
    if valid:
        key_fingerprint = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12]
        return AuthenticatedUser(user_id=f"key:{key_fingerprint}")
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key"
    )
