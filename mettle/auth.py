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
    if not isinstance(api_key, str) or not api_key:
        return False
    candidate = api_key.encode("utf-8")
    valid_keys = [
        key.strip().encode("utf-8")
        for key in os.getenv("METTLE_API_KEYS", "").split(",")
        if key.strip()
    ]
    matched = False
    for key in valid_keys:
        if secrets.compare_digest(candidate, key):
            matched = True
    return matched


async def require_authenticated_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> AuthenticatedUser:
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
        )

    api_key = credentials.credentials
    environment = os.getenv("METTLE_ENVIRONMENT", "development").lower()
    dev_mode = (
        os.getenv("METTLE_DEV_MODE", "false").lower() == "true"
        and environment != "production"
    )
    valid = dev_mode or is_configured_api_key(api_key)
    if valid:
        key_fingerprint = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12]
        return AuthenticatedUser(user_id=f"key:{key_fingerprint}")
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key"
    )
