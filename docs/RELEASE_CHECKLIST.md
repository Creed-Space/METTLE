# METTLE release checklist

## Candidate identity

* [ ] Tag equals `v` plus the package version.
* [ ] The tag is annotated, resolves to the workflow SHA, and belongs to the
  reviewed `main` history.
* [ ] Full source SHA is recorded and matches the checked-out tag.
* [ ] `/api/health`, `/api/health/live`, and `/api/health/ready` report that
  exact SHA, and `X-METTLE-Source-Revision` agrees. Production readiness rejects
  an absent or malformed source identity.
* [ ] Working tree is clean, or every intentional generated artifact is bound by
  a recorded digest and publication remains blocked.
* [ ] No staged or recent-history file exceeds 100 MB (100,000,000 bytes).

## Protocol and credentials

* [ ] Credential schema and suite policy match `mettle/protocol.py`.
* [ ] Release notes state schema, policy, public-key, compatibility, and known-limit changes.
* [ ] Python, JavaScript, and compiled Rust fixtures agree.
* [ ] Expiry, unknown-version, tier recomputation, signature, replay, ownership,
  rate-limit, and cancellation mutants are killed.
* [ ] Active and verify-only public keys match the production publication receipt.
* [ ] Independent staging consumer rejects tampering and expiry.

## Build and supply chain

* [ ] Python 3.11 CI and Python 3.10 through 3.14 clean-wheel smokes pass on the SHA.
* [ ] Wheel and source distribution build, install, expose the CLI, and pass `twine check`.
* [ ] Two clean Linux builders and one clean macOS builder produce byte-identical
  wheel and source-distribution hashes for the exact source SHA.
* [ ] The public PyPI wheel passes a clean eleven-tool MCP handshake and omits
  `mettle_auto_verify`; exact public names and hashes match independent
  source-built reproducibility evidence before any public wheel is installed or
  executed in an OIDC-authorized job.
* [ ] Official MCP Registry readback is active, latest, and points to the same
  PyPI version and package.
* [ ] Hashed production lock installs cleanly.
* [ ] Runtime and development dependency audits pass.
* [ ] Secret scan, Bandit, Ruff, mypy, Vulture, coverage, npm audit, and frontend checks pass.
* [ ] SBOM, SHA256SUMS, build provenance, curated notes, and
  `RELEASE-MANIFEST.json` are attached.

## Assurance and publication

* [ ] Before publication, inspect `ASSURANCE-INDEX.json` in the prepared bundle
  against [C1 through C9](ASSURANCE_CASE.md). Obtain the release authority's
  decision on the exact claims and open limitations. A tag authorizes the
  package workflow only. It never initiates production deployment.
* [ ] If GitHub publication failed after package publication, use
  `recover-github-release.yml` from reviewed main with the existing annotated
  tag, full source SHA and failed run ID. Require the original prepared bundle
  and distribution receipts. Stop if evidence is missing or stale. Preserve
  older bundles without an index as historical records. Never synthesize a
  replacement approval or republish packages during recovery.

## Runtime and operations

* [ ] Migration upgrade, schema readiness, isolated backup restore, and restart pass.
* [ ] Two-worker legacy and authenticated session authority passes.
* [ ] Redis loss, recovery, and failover receipts identify the SHA and topology.
* [ ] Holder soak, bounded load, production CORS, trusted host, proxy identity,
  security headers, and post-deploy smoke pass.
* [ ] Verify the [Hetzner configuration](runbooks/HETZNER_CONFIGURATION.md)
  and retain a redacted topology and settings receipt for the candidate.
* [ ] Obtain separate production approval. Dispatch `deploy-hetzner.yml` from
  `main` with the approved full `reviewed_sha`. Require exact identity, green
  candidate CI and production environment approval before transfer. Check that
  the environment has required reviewers configured before relying on this gate.
* [ ] Archive the run-specific `HETZNER-DEPLOYMENT.json` alongside the manifest.
  Both `mettle.sh` and `mettle.is` must serve the reviewed SHA in readiness
  bodies and headers. Preserve each observation without changing prior assets.
* [ ] The public MCP handshake exposes exactly eleven tools and does not expose
  `mettle_auto_verify`; no tool invocation is needed for this release check.
* [ ] Rollback target and signing-key incident procedure are rehearsed.

## Product, privacy, and governance

* [ ] Browser routes, responsive sizes, keyboard, focus, zoom, reduced motion,
  captions, transcript, automated accessibility, performance, cache, links, and metadata pass.
* [ ] Human visual, caption, assistive-technology, and device review receipts exist.
* [ ] Retention and deletion receipts cover application and provider systems.
* [ ] Held-out fairness data is rights-cleared, privacy-minimal, sufficient, and reviewed.
* [ ] Independent cryptography, adversarial ML, accessibility, privacy, and bilateral dispositions are complete.
* [ ] A material agent-control change has an independent schema-only discovery,
  recovery, authority, and resource-efficiency review disposition.
* [ ] Publication authority has approved the exact claims and limitations.

## Release receipt

Record tag, source SHA, deployed SHA, the Hetzner workflow run and attempt,
rollback targets, workflow URLs, artifact hashes, protocol versions, key
fingerprints, review receipts, rollback candidate, open gates, and release-authority
identity in one append-only receipt.

Working if: no checkbox is satisfied by a different SHA or evidence class, every
open checkbox is labeled as a gate, and the release manifest makes limitations
visible to consumers.
