"""Stable public error categories for HTTP boundaries."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, Field

ERROR_CODES_BY_STATUS = {
    400: "invalid_request",
    401: "authentication_required",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    410: "session_gone",
    413: "request_too_large",
    422: "validation_error",
    429: "rate_limited",
    500: "internal_error",
    502: "upstream_error",
    503: "dependency_unavailable",
    504: "upstream_timeout",
}


class ApiError(BaseModel):
    """Body of every METTLE error response except 422."""

    detail: str = Field(description="Explanation for a person to read")
    code: str = Field(description="Stable category for a client to branch on")


def error_code_for_status(status_code: int) -> str:
    """Return a stable category without exposing an internal exception name."""
    return ERROR_CODES_BY_STATUS.get(status_code, "request_error")


def error_responses(descriptions: Mapping[int, str]) -> dict[int | str, dict[str, Any]]:
    """Document a route's error responses with their shared body.

    A 429 always carries ``Retry-After``, so its header is documented here too.
    """
    responses: dict[int | str, dict[str, Any]] = {}
    for status_code, description in descriptions.items():
        response: dict[str, Any] = {"model": ApiError, "description": description}
        if status_code == 429:
            response["headers"] = {
                "Retry-After": {
                    "description": "Seconds to wait before trying again",
                    "schema": {"type": "integer", "minimum": 1},
                }
            }
        responses[status_code] = response
    return responses
