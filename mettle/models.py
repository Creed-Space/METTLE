"""METTLE: Pydantic models for challenge/response protocol."""

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ChallengeType(str, Enum):
    SPEED_MATH = "speed_math"
    CHAINED_REASONING = "chained_reasoning"
    # B105 is a false positive here; this is a public challenge type identifier.
    TOKEN_PREDICTION = "token_prediction"  # nosec B105
    INSTRUCTION_FOLLOWING = "instruction_following"
    CONSISTENCY = "consistency"


class Difficulty(str, Enum):
    BASIC = "basic"
    FULL = "full"


class Challenge(BaseModel):
    """A METTLE challenge to be solved."""

    id: str = Field(..., description="Unique challenge ID")
    type: ChallengeType
    prompt: str = Field(..., description="The challenge prompt/question")
    data: dict[str, Any] = Field(
        default_factory=dict, description="Additional challenge data"
    )
    issued_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    expires_at: datetime
    time_limit_ms: int = Field(..., description="Maximum allowed response time in ms")

    def sanitized(self) -> "Challenge":
        """Return a copy with answers and structured solver hints removed."""
        secret_keys = {
            "expected_answer",
            "expected_keywords",
            "chain",
            "instructions",
            "a",
            "b",
            "op",
            "instruction_kind",
            "marker",
            "word_count",
            "starting_digit",
        }
        clean_data = {k: v for k, v in self.data.items() if k not in secret_keys}
        return Challenge(
            id=self.id,
            type=self.type,
            prompt=self.prompt,
            data=clean_data,
            issued_at=self.issued_at,
            expires_at=self.expires_at,
            time_limit_ms=self.time_limit_ms,
        )


class ChallengeRequest(BaseModel):
    """Request for a new challenge."""

    difficulty: Difficulty = Difficulty.BASIC
    entity_id: str | None = Field(
        None, description="Optional self-asserted entity label; not verified"
    )


class ChallengeResponse(BaseModel):
    """Response to a challenge."""

    challenge_id: str
    answer: Any
    entity_id: str | None = None


class VerificationResult(BaseModel):
    """Result of verifying a challenge response."""

    challenge_id: str
    challenge_type: ChallengeType
    passed: bool
    details: dict[str, Any] = Field(default_factory=dict)
    response_time_ms: int
    time_limit_ms: int


class BadgeInfo(BaseModel):
    """Server-issued METTLE badge metadata."""

    token: str = Field(
        ...,
        description="The signed badge token (HS256 JWT); check it with POST /api/badge/verify",
    )
    expires_at: datetime = Field(..., description="When the badge expires")
    freshness_nonce: str | None = Field(
        None, description="Nonce for freshness verification"
    )
    signed: bool = Field(
        False,
        description="Always true for issued badges; retained for compatibility",
    )
    jti: str | None = Field(None, description="Unique badge ID for revocation")
    credential_schema_version: str | None = Field(
        default=None, description="Credential envelope semantics version"
    )
    suite_policy_version: str | None = Field(
        default=None, description="Challenge policy used to interpret the tier"
    )


class MettleResult(BaseModel):
    """Overall METTLE quick screening result."""

    entity_id: str | None
    verified: bool = Field(
        default=False,
        description="Whether at least 80% of this session's challenges were answered correctly within their time limits. Not proof of identity or of any other property of the respondent. The authenticated suite API uses `verified` to mean every selected suite passed",
    )
    screening_passed: bool = Field(
        default=False,
        description="Compatibility alias for the challenge-threshold outcome",
    )
    assurance: str = Field(default="mettle_behavioral_verification")
    credential_eligible: bool = Field(default=False)
    tier: str = Field(
        default="none",
        description="Quick-API tier for a passing session (bronze for basic, silver for full); a tier without a badge is not a credential",
    )
    passed: int
    total: int
    pass_rate: float
    results: list[VerificationResult]
    issued_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    badge: str | None = Field(
        None, description="Signed, time-limited METTLE badge when one was issued"
    )
    badge_info: BadgeInfo | None = Field(
        None, description="Metadata for the server-issued badge"
    )


class MettleSession(BaseModel):
    """A METTLE quick screening session."""

    session_id: str
    # Absent on old stored sessions. Never grade an in-flight prompt with a
    # different policy just because its worker has been upgraded.
    suite_policy_version: str | None = None
    entity_id: str | None
    difficulty: Difficulty
    challenges: list[Challenge]
    results: list[VerificationResult] = Field(default_factory=list)
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed: bool = False
    completed_at: datetime | None = Field(
        default=None,
        description="When the last answer was accepted; dates every read of the result",
    )
    opened: bool = Field(
        default=True,
        description="False until the owner first reads a session created in a batch",
    )
    access_token_hash: str = Field(
        description="SHA-256 digest of the bearer token for legacy session access"
    )
    badge_info: BadgeInfo | None = Field(
        default=None,
        description="Stable server-issued badge metadata for a completed session",
    )
