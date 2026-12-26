# VCP and METTLE Verification Credentials

## Security Status

VCP input is caller-supplied metadata. METTLE does not currently verify its provenance or countersign its governance claims. METTLE credentials attest separately to completed challenge results.

The integration has two bounded surfaces:

1. A session may use VCP fields to generate additional behavioral questions.
2. `include_vcp=true` returns a signed METTLE credential when a complete tier range passes, or an unsigned evidence receipt otherwise.

Parsed VCP metadata never raises a tier or authenticates a constitution, runtime control, or operator.

## Result Semantics

A tier-qualifying completed session returns:

```json
{
  "overall_passed": true,
  "verified": true,
  "assurance": "mettle_behavioral_verification",
  "credential_eligible": true,
  "tier": "bronze"
}
```

The suite policy defines Bronze as Suites 1 through 5, Silver 1 through 7, Gold 1 through 9, and Platinum 1 through 11, and only credential-eligible passes count toward a range. Under the current suite policy, Suites 6 through 9 and 11 are not credential-eligible, so the authenticated API issues Bronze at most today; their passes appear under `supplemental_suites_passed`. Suite 12 is supplemental. Partial, failed, cherry-picked, self-report-only, or LLM-only results remain tier `none`.

## Creating a Session

```bash
curl -X POST https://mettle.sh/api/mettle/sessions \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "suites": ["all"],
    "difficulty": "standard",
    "vcp_token": "VCP:3.1:agent-42\nC:professional.safe.balanced@2.0.0"
  }'
```

When Suite 9 is present, parsed VCP fields may shape additional behavioral probes. Agreement with those fields does not verify that the supplied token, constitution, or claimed runtime state is genuine.

## Signed Verification Credential

```bash
curl "https://mettle.sh/api/mettle/sessions/$SESSION_ID/result?include_vcp=true" \
  -H "Authorization: Bearer $API_KEY"
```

Illustrative result from an unpublished local candidate. Use the signed
[compatibility fixtures](COMPATIBILITY.md) for verification tests.

```json
{
  "tier": "bronze",
  "vcp_attestation": {
    "auditor": "mettle.creed.space",
    "auditor_key_id": "mettle-vcp-v1",
    "attestation_type": "mettle-verification-credential",
    "reviewed_at": "2026-12-26T12:00:00+00:00",
    "expires_at": "2026-12-26T13:00:00+00:00",
    "content_hash": "sha256:abc123...",
    "metadata": {
      "session_id": "...",
      "subject_id": "authenticated-user-id",
      "entity_id": "caller-supplied-agent-id",
      "entity_id_binding": "self_asserted_by_authenticated_subject",
      "tier": "bronze",
      "verified": true,
      "assurance": "mettle_behavioral_verification",
      "credential_eligible": true,
      "suites_passed": ["adversarial", "native", "..."],
      "suites_failed": [],
      "pass_rate": 1.0,
      "credential_schema_version": "1.1",
      "suite_policy_version": "2026-08-14",
      "jti": "32-lowercase-hex-characters",
      "credential_status": {
        "protocol": "mettle-credential-status-v1",
        "endpoint": "https://mettle.sh/api/mettle/credentials/status",
        "method": "POST"
      }
    },
    "signature": "ed25519:...",
    "credential_issued": true
  }
}
```

The Ed25519 signature covers the complete credential envelope. Consumers obtain
the issuer public key from `/api/mettle/.well-known/vcp-keys`. Portable
acceptance requires schema `1.1`, a supported suite policy and a fresh
issuer-signed good status receipt. Version 0.5.13 verifies proposed `2026-12-26`
and current `2026-08-14` receipts subject to their original expiry and
revocation checks. Retired, omitted and unknown versions fail closed.
The 0.5.12 verifier requires an update to accept the new policy.
Preserve the signed policy in downstream records. The earlier identifier
alone cannot distinguish the tag from post-tag scoring repairs.

A `mettle-presence-credential` also fails generic portable acceptance
and must use the fresh holder-presentation protocol. A result without a complete
tier range uses `mettle-evidence-receipt`, has a null signature, and sets
`credential_issued=false`.

## Governance Metadata

When a VCP token is supplied, METTLE may return a parsed snapshot:

```json
{
  "governance_attestation": {
    "entity_id": "agent-42",
    "session_id": "...",
    "tier": "bronze",
    "source_vcp_hash": "...",
    "source_verified": false,
    "framework": "custom",
    "framework_version": "2.0.0",
    "constitutional_hash": "...",
    "has_action_gate": false,
    "has_drift_detection": false,
    "has_bilateral": false,
    "observed_at": "2026-07-13T12:00:00+00:00",
    "expires_at": "2026-07-13T13:00:00+00:00",
    "attestation_signature": null
  }
}
```

`source_vcp_hash` identifies the exact supplied text. It is not a trust allowlist. Environment variables cannot turn these fields true because deployment configuration is not evidence about the subject runtime.

## Operator Boundary

METTLE does not accept or return an operator commitment. It does not authenticate
an operator identity, contact method, or relationship to the subject. Callers
must not place raw or hashed operator contact details in VCP metadata because the
metadata is self-supplied, and low-entropy digests are recoverable by guessing.

## CSM-1 Parsing

METTLE accepts the following metadata format:

```text
VCP:<version>:<profile_id>
C:<constitution_id>@<version>
P:<persona>:<adherence_level>
G:<goal>
X:<extensions>
F:<filters>
S:<scope>
R:<restrictions>
```

Only the `VCP:` header is required. An existing `MT:` line is treated as opaque caller metadata and is not trusted.

## Future Strengthening

Subject-key proof of possession and audience binding are available today through
the separate [Presence protocol](PRESENCE_PROTOCOL.md). Authenticated operator
relationships, managed key rotation, provider or hardware attestation, and a
published relying-party profile can strengthen later versions. Raw VCP digests,
environment switches, and LLM-only scores remain outside the tier policy.
