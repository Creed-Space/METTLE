# Hetzner configuration review

The release operator compares the approved deployment workflow and host
baseline against the active configuration before dispatch and after any
topology change. Request a redacted readback from the authorized host operator.
If the baseline, readback or independent review is missing, record an open gate
and withhold operational acceptance.

Record the source SHA, UTC time, reviewer, workflow digest, target host and
service, previous SHA, expected domains, rollback target and the following
comparisons. Record match, drift or unknown for each item.

* Verify the pinned SSH host identity, archive receiver, service identity,
  runtime and production lock, and the source revision passed to the service.
* Verify both HTTPS routes, Caddy upstream and trusted proxy boundaries,
  allowed hosts, CORS and the rate-limit client identity. The old provider's
  trust ranges cannot establish these settings. Rate limiting remains unproven
  until there is a current host review and independent acceptance receipt.
* Confirm production mode, database schema head, PostgreSQL and Redis authority,
  transport verification, retention controls and active public key identifiers.
  Never include credentials, connection strings, private files or secret digests.

Stop on drift. Review and approve any correction separately, then repeat the
comparison. The workflow appends a distinct artifact for each successful run
and attempt. Archive it before expiry with the hand-reviewed configuration
record. Its HTTPS observations prove readiness and revision only. They cannot
close the full configuration, MCP, storage or signing gates.
