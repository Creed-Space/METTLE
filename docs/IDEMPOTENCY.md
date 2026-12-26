# METTLE retry and idempotency contract

METTLE does not accept an `Idempotency-Key` header. Retry safety therefore comes
from endpoint semantics, session tokens, challenge identifiers, Redis locks, and
single-winner credential caching.

| Operation | Duplicate behavior | Safe client action |
|---|---|---|
| Start quick session | Every accepted request creates a new session and token. | Do not retry blindly after an ambiguous network failure. Start again only if an extra session is acceptable. |
| Start authenticated session | Every accepted request creates a new session and reserves quota. Failed or canceled construction releases its reservation. | Query or retain the returned session ID. An ambiguous creation is not idempotent. |
| Submit quick answer | The current challenge ID and session token must match. Ordinary replays are rejected. If SQL committed a terminal decision and the live session is still one answer behind, the first matching retry repairs it and returns the original verdict without grading again. | After an uncertain response, read status with the same token. Send an answer only for the outstanding prompt. The server reports the original issue time and a fresh estimate in `remaining_ms`. |
| Submit authenticated suite or round | Session ownership, expected suite or round, and a distributed session lock serialize mutation. Completed work cannot be applied twice. A request that finds the session busy, or loses its lock before it can save, gets `409` and changes nothing. | Read session status or feedback before retry. Feedback on the latest round includes the next round's data. In a Presence session, status repeats the outstanding challenge as `current_challenge`. |
| Read result | Read-only. | Retry freely with the same authorization. |
| Request signed authenticated credential | The first signed envelope wins through Redis `SET NX`; concurrent and later result reads return the same credential. Unsigned evidence is not cached as issuance. | Retry result reads freely. |
| Read quick result and badge | Status and result reads can repair an interrupted final save under the live session lock. They reuse the committed timestamp, verdicts and optional badge. Recovery never recreates an expired or missing Redis session. | Retry with the same token. Start over if an unfinished prompt belongs to a superseded policy (HTTP 410). |
| Verify badge or credential | Read-only except for status metrics. | Retry freely. |
| Create presentation challenge | Every accepted request creates a fresh nonce. | Do not assume two responses identify the same presentation. |
| Verify presentation | A successful call consumes the challenge exactly once. Replays fail. A failed holder signature does not consume a valid challenge. | Retry only after checking whether the first call succeeded. If uncertain, request a fresh challenge. |
| Revoke badge or Presence JTI | Repeating a known revocation does not restore authority. The response may identify it as already revoked. | Retry with the same target and evidence after an ambiguous transport failure. |
| Register webhook | The authenticated entity ID is the key. A repeat replaces URL, events, secret, and creation time. | Send the complete desired configuration on every retry. |
| Unregister webhook | First success removes it; a later call returns not found. | Treat not found after an ambiguous first response as consistent with success. |
| Register API key | Every success creates a distinct secret. | Never retry blindly. Revoke unintended duplicates through the admin path. |
| Rotate Ed25519 key | Configuration is declarative, but a changed private key under an existing ID is invalid. | Use a new key ID and verify overlap before removing the old public key. |
| Hetzner deployment | Manual dispatch from `main` requires the independently reviewed SHA and successful candidate checks. Deployments run one at a time. | A newer main tip requires a new review. Check both domains for readiness and the approved revision before declaring success. |

Working if: duplicate answer and presentation tests fail closed, concurrent
credential reads return byte-equivalent envelopes, cancellation restores quota,
and operational retries never create untracked keys, sessions, or deploys.

The target control plane adds operation IDs, request-digest-bound idempotency keys,
resource revisions, and server-issued action IDs. See
`docs/AGENT_CONTROL_PLANE.md` and Phase 2 of
`docs/AGENTIC_SYSTEM_ROADMAP.md`. Until implemented, clients must follow the
operation-specific current rules above.
