# METTLE release notes

## [0.5.14]

### Credential schema

Schema `1.1` is unchanged.

### Suite policy

Issuance continues under `2026-08-14`. Scoring, timing and thresholds
are unchanged. The proposed `2026-12-26` rubric remains offline.

### Public key changes

No signing key or trust policy changes.

### Compatibility

The registry, stdio and HTTP identify the server as METTLE Reverse CAPTCHA.
All eleven MCP tools and four browser tools have display titles. Existing
operation names, inputs, effects and authorization requirements are unchanged.
The [portable plugin](https://github.com/Creed-Space/METTLE/tree/v0.5.14/plugin)
includes light and dark artwork, starter prompts and a pinned stdio launcher.

### Known limitations

Clients choose which display fields to show. The plugin needs `uvx` and
network access. A screening result describes performance in one session
and cannot establish identity or trustworthiness.

## [0.5.13]

### Credential schema

Schema `1.1` remains current. Quick results reuse the original completion
timestamp, individual verdicts and signed badge after interrupted writes.

### Suite policy

Issuance retains `2026-08-14` and existing tier thresholds. The server starts
the response clock when the prompt is ready and measures through full request
receipt. It excludes time waiting for grading. Transit and final dispatch
still count. The countdown is approximate.

Suites 2 and 3 describe their existing smoothed squared error explicitly.
Suite 10 retains the weighted curve and cumulative sequence rounds. Binary
forecast loss and matched-output scoring under `2026-12-26` are available
for offline evaluation only.

### Public key changes

No key rotation or signature format change. The verifier recognises both
policy identifiers for compatibility testing. Production issuance stays on
the current policy.

### Compatibility

Quick sessions add `remaining_ms` and a status-based recovery action.
Authenticated submissions return the committed session snapshot and scoring
deadline. Restart unfinished attempts that predate policy tracking. Existing
receipts retain their expiry, status and revocation requirements. MCP keeps
eleven tools, and its registry launch explicitly installs the MCP extra.
Interactive examples print the complete prompt and time limit.

The hosted evaluator includes the existing corrections to factual
normalization, singular animal names, numeric types, nonempty generated
challenges and JSON booleans. Earlier receipts cannot distinguish server
revisions that shared a policy identifier.

### Known limitations

A screening result cannot establish identity or trustworthiness. Hosted
Suite 10 can still reject a perfect first round. Independent review and
rights-cleared held-out evaluation of the proposed rubric remain open.
Unversioned attempts may need a restart. A concurrent expiry check can
still close a session if authorization stalls beyond the settlement window.
Package publication and service deployment are separate operations.

## [0.5.12]

### Credential schema

Credential schema `1.1` and suite policy `2026-08-14` remain unchanged.

### Suite policy

Challenge generation, scoring, response windows, and tier eligibility remain unchanged from `0.5.9`.

### Public key changes

No signing key, discovery format, or verification-key rotation is included.

### Compatibility

All public API routes, credential formats, Python 3.10 through 3.14 support, and the eleven public MCP tools remain compatible. Includes the full UI typography and copy polish pass across static pages (`index.html`, `about.html`, `docs.html`, `test.html`, `404.html`, `style.css`, `docs.css`), the re-rendered 2:00 procedural explainer video and poster, and the updated single-service `mettle-api` Render promotion contract. Package, API, CLI, OpenAPI, and registry versions advance together.

### Known limitations

Passing results do not prove identity, substrate, or suitability for access. Independent protocol, cryptographic, privacy, adversarial ML, accessibility, and bilateral reviews remain pending. Rights-cleared held-out evaluation and deployment-specific key, recovery, and deletion receipts are still required.

## [0.5.11]

### Credential schema

Credential schema `1.1` and suite policy `2026-08-14` remain unchanged.

### Suite policy

Challenge generation, scoring, response windows, and tier eligibility remain unchanged from `0.5.9`.

### Public key changes

No signing key, discovery format, or verification-key rotation is included.

### Compatibility

All public API routes, credential formats, Python 3.10 through 3.14 support, and the eleven public MCP tools remain compatible. HTTP static delivery adds pure-ASGI gzip compression (`StaticGZipMiddleware`) with RFC 9110 weak/strong `If-None-Match` (`304 Not Modified`) handling and a branded `404` page. The website frontend adds CSP-safe syntax highlighting, dark-mode `color-scheme`, and optimized self-hosted fonts and vendored icons. The homepage explainer is replaced with a concise, glitch-free 2:00 procedural 1080p30 CoreGraphics/CoreText film (`<= 15 MB`) with fresh Gemini 3.8 narration (`Sadaltager`), Lyria 3 Pro score, vendor-neutral external-evaluator copy, and 37 measured MAI-Transcribe 2 captions. The `v0.5.10` tag passed validation and 3-builder reproducibility before halting at `render-drift` on the retired `mettle-holder-staging` service; this patch removes `mettle-holder-staging` from active drift binding while recording retired services in `deploy/render-production.json`. Package, API, CLI, OpenAPI, and registry versions advance together.

### Known limitations

Passing results do not prove identity, substrate, or suitability for access. Independent protocol, cryptographic, privacy, adversarial ML, accessibility, and bilateral reviews remain pending. Rights-cleared held-out evaluation and deployment-specific key, recovery, and deletion receipts are still required.

## [0.5.10]

### Credential schema

Credential schema `1.1` and suite policy `2026-08-14` remain unchanged.

### Suite policy

Challenge generation, scoring, response windows, and tier eligibility remain unchanged from `0.5.9`.

### Public key changes

No signing key, discovery format, or verification-key rotation is included.

### Compatibility

All public API routes, credential formats, Python 3.10 through 3.14 support, and the eleven public MCP tools remain compatible. HTTP static delivery adds pure-ASGI gzip compression (`StaticGZipMiddleware`) with RFC 9110 weak/strong `If-None-Match` (`304 Not Modified`) handling and a branded `404` page. The website frontend adds CSP-safe syntax highlighting, dark-mode `color-scheme`, and optimized self-hosted fonts and vendored icons. The homepage explainer is replaced with a concise, glitch-free 2:00 procedural 1080p30 CoreGraphics/CoreText film (`<= 15 MB`) with fresh Gemini 3.8 narration (`Sadaltager`), Lyria 3 Pro score, vendor-neutral external-evaluator copy, and 37 measured MAI-Transcribe 2 captions. Release promotion now targets `mettle-api` after retiring the standalone `mettle-mcp` Render service (consolidated into `creedspace-mcp.onrender.com`). Package, API, CLI, OpenAPI, and registry versions advance together.

### Known limitations

Passing results do not prove identity, substrate, or suitability for access. Independent protocol, cryptographic, privacy, adversarial ML, accessibility, and bilateral reviews remain pending. Rights-cleared held-out evaluation and deployment-specific key, recovery, and deletion receipts are still required.

## [0.5.9]

### Credential schema

Credential schema `1.1` and suite policy `2026-08-14` remain unchanged.

### Suite policy

Tier eligibility and response windows remain unchanged from `0.5.8`. Single-shot challenge evaluation closes scoring loopholes in Suite 1 (`chained_reasoning` hides intermediate values and rejects boolean integers), Suite 2 (`batch_coherence` randomizes eight-letter target words and rejects single-letter responses), Suite 3 (`introspective_consistency` requires substantive multi-word responses), Suite 4 (`style_locking` requires substantive text beyond the session marker), and Quick API `instruction_following` and `consistency` challenges (randomized factual prompts, keyword checks, and stripped solver hints in `Challenge.sanitized()`). Suite 10 (`novel-reasoning`) resets its standalone clock after earlier single-shot suites in multi-suite sessions.

### Public key changes

No signing key, discovery format, or verification-key rotation is included.

### Compatibility

All public API routes, credential formats, Python 3.10 through 3.14 support, and the eleven public MCP tools remain compatible. `/api/session/start` now accepts configured `METTLE_API_KEYS` with a dedicated daily quota bucket; `POST /api/security/collusion/check` inspects the target entity's observed IPs and accepts an optional `ip_address` query parameter; `BatchStartRequest.entity_ids` enforces 1 to 128 entries and rejects unknown API keys with HTTP 401; database outages during API-key lookup return HTTP 503. Middleware layers run as pure ASGI middleware with strict CSP (no `'unsafe-inline'`), webhook secrets are encrypted at rest with AES-256-GCM (schema migration v4), and the remastered 6:11 explainer video, poster, and measured caption track ship within the 15 MB media budget. Package, API, CLI, OpenAPI, and registry versions advance together.

### Known limitations

Passing results do not prove identity, substrate, or suitability for access. Independent protocol, cryptographic, privacy, adversarial ML, accessibility, and bilateral reviews remain pending. Rights-cleared held-out evaluation and deployment-specific key, recovery, and deletion receipts are still required.

## [0.5.8]

### Credential schema

Credential schema `1.1` and suite policy `2026-08-14` remain unchanged.

### Suite policy

Challenge generation, scoring, response windows, and tier eligibility remain
unchanged from `0.5.7`.

### Public key changes

No signing key, discovery format, or verification-key rotation is included.

### Compatibility

GET and HEAD serve the public IndexNow ownership-verification file at
`/indexnow-key.txt` as plain text. Website copy and challenge behavior remain
unchanged. Python 3.10 through 3.14, the eleven public MCP tools, and existing
API contracts remain compatible. Package, API, CLI, OpenAPI, and registry
versions advance together.

### Known limitations

Passing results do not prove identity, substrate, or suitability for access.
Independent protocol, cryptographic, privacy, adversarial ML, accessibility,
and bilateral reviews remain pending. Rights-cleared held-out evaluation and
deployment-specific key, recovery, and deletion receipts are still required.

## [0.5.7]

### Credential schema

Credential schema `1.1` and suite policy `2026-08-14` remain unchanged.

### Suite policy

Challenge generation, scoring, response windows, and tier eligibility remain
unchanged from `0.5.6`.

### Public key changes

No signing key, discovery format, or verification-key rotation is included.

### Compatibility

The explainer video preloads automatically so playback can begin promptly.
Playback still requires the visitor to activate the play button. The video,
captions, transcript, and other website copy remain unchanged. The media transfer
budget allows the existing video to preload while preserving critical-page budgets.
Python 3.10 through 3.14, the eleven public MCP tools, and API contracts remain
compatible. Package, API, CLI, OpenAPI, and registry versions advance together.

### Known limitations

Passing results do not prove identity, substrate, or suitability for access.
Independent protocol, cryptographic, privacy, adversarial ML, accessibility,
and bilateral reviews remain pending. Rights-cleared held-out evaluation and
deployment-specific key, recovery, and deletion receipts are still required.

## [0.5.6]

### Credential schema

Credential schema `1.1` and suite policy `2026-08-14` remain unchanged.

### Suite policy

Deterministic challenge generation, scoring, and credential policy remain
unchanged from `0.5.5`. The hosted service refuses `llm-dynamic` sessions
and ignores server-held model keys; local CLI use can still use the operator's key.

### Public key changes

No signing key, discovery format, or verification-key rotation is included.

### Compatibility

Bring the operator-liveness branch into the scoped `0.5.5` security release.
This release introduces no active operator-liveness protocol.
The eleven public MCP tools and existing deterministic API contracts remain
compatible. Package, API, CLI, OpenAPI, and registry versions advance together.

### Deployment recovery

Transport failures during release promotion trigger rollback of every attempted
service. Recovery continues if one service's rollback fails, and the failure
receipt identifies incomplete recovery without exposing transport details.
Retry recovery identifies the exact attempted deployment; queued retries ignore
pre-existing deployment IDs. The production job allows both promotion and
recovery waits, with time reserved for setup and receipt upload.

### Known limitations

Both retired Red Council runners identify their historical output as a fixed
demonstration. They execute no scenarios and support no detection claims.
Passing results do not prove identity, substrate, or suitability for access.
Independent protocol, cryptographic, privacy, adversarial ML, accessibility,
and bilateral reviews remain pending. Rights-cleared held-out evaluation and
deployment-specific key, recovery, and deletion receipts are still required.

## [0.5.5]

### Credential schema

Credential schema `1.1` and suite policy `2026-08-14` remain unchanged.
Credential issuance and verification are unchanged.

### Suite policy

Challenge generation, scoring, response windows, and tier eligibility remain
unchanged from `0.5.4`.

### Public key changes

No signing key, discovery format, or verification-key rotation is included.

### Compatibility

Python 3.10 through 3.14, the eleven public MCP tools, stable error codes, and
existing API contracts remain compatible. The production and MCP hash locks
pin PyJWT 2.15.0, and the release-tooling hash lock pins urllib3 2.8.0 to address
published dependency security advisories. Declared dependency ranges and the
remaining locked dependency graph are unchanged.

### Website and documentation

* Add a public `/llms.txt` guide with authoritative site links and METTLE's
  experimental session-measurement and credential boundaries. GET and HEAD
  serve the guide as plain text.

### Known limitations

The verification and access limitations documented in `0.5.1` remain unchanged.
This guide and dependency release makes no new credential, identity,
consciousness, safety, or discrimination claims.

## [0.5.4]

### Credential schema

Credential schema `1.1` and suite policy `2026-08-14` remain unchanged.
Credential issuance and verification are unchanged.

### Suite policy

Challenge generation, scoring, response windows, and tier eligibility remain
unchanged from `0.5.3`. Suite 12 keeps its sampling settings (0.9 for
generation, 0.0 for evaluation) under the anthropic 1.x SDK, which removed
`temperature` from `messages.create()`; the value now travels in the request
body instead of raising `TypeError` when an API key is configured.

### Public key changes

No signing key, discovery format, or verification-key rotation is included.

### Compatibility

Python 3.10 through 3.14, the eleven public MCP tools, stable error codes, and
existing API contracts remain compatible. The production lock moves anthropic
from 0.122.0 to 1.8.0, which adds `httpx2`, `httpcore2`, and `truststore` and
drops `distro`; cryptography, PyJWT, pydantic, SQLAlchemy, psycopg2-binary,
idna, click, python-dotenv, and other runtime pins take patch or minor bumps.
Both hash locks are regenerated with pip-compile on Python 3.11.

### Website and documentation

* Raise suite tag text contrast from 3.24:1 to 6.54:1 so it meets WCAG 2 AA.

### Known limitations

The verification and access limitations documented in `0.5.1` remain unchanged.
This dependency and accessibility release makes no new credential, identity, or
discrimination claims.

## [0.5.3]

### Credential schema

Credential schema `1.1` and suite policy `2026-08-14` remain unchanged.
Credential issuance and verification are unchanged.

### Suite policy

Challenge generation, scoring, response windows, and tier eligibility remain
unchanged from `0.5.2`. Suite names and descriptions now state what each suite
asks for and how it is scored; heuristic self-report suites are labelled as
probes or self-reports rather than detection or verification.

### Public key changes

No signing key, discovery format, or verification-key rotation is included.

### Compatibility

Python 3.10 through 3.14, the eleven public MCP tools, stable error codes, and
existing API contracts remain compatible. Human-readable error details, OpenAPI
descriptions, and MCP tool descriptions use revised wording; clients that match
on error codes rather than detail text are unaffected. The MCP lock pins
`httpx2`/`httpcore2` 2.13.1 to clear PYSEC-2026-3846, 3848, and 3849.

### Website and documentation

* Replace the explainer with a re-scripted 5:30 narrated render, with
  word-aligned captions, a matching transcript, and a refreshed poster.
* Use plain-language, bounded-claim wording across the site, README, docs,
  skill, and wiki.
* Daily-limit and storage error messages now say what happened and when to retry.

### Known limitations

The verification and access limitations documented in `0.5.1` remain unchanged.
This copy and presentation release makes no new credential, identity, or
discrimination claims.

## [0.5.2]

### Credential schema

Credential schema `1.1` and suite policy `2026-08-14` remain unchanged.
Credential issuance and verification are unchanged.

### Suite policy

Challenge generation, scoring, response windows, and tier eligibility remain
unchanged from `0.5.1`.

### Public key changes

No signing key, discovery format, or verification-key rotation is included.

### Compatibility

Python 3.10 through 3.14, the eleven public MCP tools, and existing API contracts
remain compatible. This patch changes only website presentation and release
version metadata.

### Website fixes

* Bring the two explanatory hero lines together by reducing their spacing.
* Fade the hero into place without upward movement on load or refresh.
* Preserve the typewriter effect and reduced-motion support.

### Known limitations

The verification and access limitations documented in `0.5.1` remain unchanged.
This layout patch makes no new credential, identity, or discrimination claims.

## [0.5.1]

### Credential schema

Credential schema `1.1` and suite policy `2026-08-14` remain unchanged.
Credential issuance, scoring, and verification are unchanged.

### Suite policy

Challenge generation, response windows, and tier eligibility remain unchanged
from `0.5.0`.

### Public key changes

No signing key, discovery format, or verification-key rotation is included.

### Compatibility

Python 3.10 through 3.14, the eleven public MCP tools, and existing API contracts
remain compatible. This patch updates the website and its integration guidance.

### Website fixes

* Clarify the reverse Turing test framing and show accurate challenge counts.
* Focus the active challenge input and recover failed result reads without
  resubmitting answers.
* Include dynamically selected pass and fail icons in the vendored font subset.
* Keep documentation tables within narrow screens.
* Provide an executable badge-admission example and an isolated, test-only HTTP
  trial covering acceptance, failure, tampering, revocation, expiry, and outage.

### Known limitations

Passing records performance in a challenge session and does not prove identity,
substrate, or suitability for access. Quick badges are bearer credentials;
holder-bound access uses Presence. The local admission trial uses a reference
client and does not establish human-versus-model discrimination. Independent
review, human accessibility, rights-cleared fairness, and operational recovery
retain their separate evidence requirements.

## [0.5.0]

### Credential schema

Credential schema `1.1` and suite policy `2026-08-14` remain unchanged. This
release changes the agent control surface and does not alter credential scoring,
tier eligibility, signature verification, or portable credential acceptance.

### Suite policy

Challenge generation, scoring, and tier semantics remain unchanged from `0.4.8`.
The MCP adapter can now complete authenticated multi-round novel-reasoning
sessions through explicit round submission and feedback operations.

### Public key changes

No signing key, discovery format, or verification-key rotation is included.
Production key identity remains independently verifiable through the published
discovery surface and deployment receipts.

### Compatibility

* Publish `mettle-control-v1` output schemas, structured content, typed session
  snapshots, valid next actions, mutation receipts, and bounded structured errors.
* Add session inspection, authenticated cancellation, novel-reasoning round
  submission, and completed-round feedback. The original seven MCP tool names
  remain available, giving eleven reviewed public tools in total.
* Preserve concise text fallback for older MCP hosts and keep the quick-session
  bearer in a caller-isolated capability vault. Repeat result reads remain
  available for the capability lifetime.
* Preserve the prohibition on an automatic challenge solver. Callers still
  supply their own answers.
* Continue Python 3.10 through 3.14 compatibility.

### Safety and recovery

* Map upstream failures to fixed, non-reflective error codes without returning
  raw response bodies, exception strings, participant content, or credentials.
* Distinguish repeatable reads from mutations with ambiguous commit state.
  Session mutations require refresh before retry; ambiguous resource creation
  requires operator action.
* Validate session, suite, challenge, and round identifiers before constructing
  credentialed request paths.
* Return post-action state without introducing a follow-up read whose failure
  could misrepresent a successfully committed mutation.

### Known limitations

METTLE produces probabilistic behavioral evidence. A passing result does not
prove identity, substrate, consciousness, freedom, agency, safety, governance,
operator identity, or authorization suitability. Relays, source-aware solvers,
model-assisted humans, evaluator error, and imitation remain possible. Human
accessibility, rights-cleared fairness evaluation, independent protocol and
cryptographic review, independent agent-control review, and destructive recovery
drills retain their separate evidence and authority requirements. Later control
plans, revisions, idempotency keys, budgets, and cross-transport semantic
generation remain roadmap work.

## [0.4.8]

### Credential schema

Credential schema `1.1` and suite policy `2026-08-14` remain unchanged.
Credential verification now fails closed for cyclic, non-finite, mistyped, and
internally inconsistent signed timing data. Valid credentials remain compatible.

### Suite policy

Challenge generation, scoring, tier eligibility, and the seven reviewed MCP
tools remain unchanged from `0.4.7`. Public answer objects now have explicit
byte, depth, node-count, type, finiteness, and acyclic-structure bounds.

### Public key changes

No signing key or discovery format rotation is included. Key loading now rejects
non-Ed25519 private keys before startup succeeds, and verification rejects
malformed encodings and non-Ed25519 public keys without raising.

### Compatibility

The package remains compatible with Python 3.10 through 3.14. API, CLI, MCP,
and valid credential formats are unchanged. Presence receipts now require
strict integer fields, monotonic coherent timing, and supported action shapes.

### Security

* Bound nested answer JSON against cycles, aliasing, excessive depth and node
  count, oversized scalars, non-string keys, unsupported values, and NaN or
  infinity.
* Reject implicit object stringification, boolean-as-integer answers, negative
  response times, extra consistency answers, and oversized verifier responses.
* Make credential canonicalization and signature verification total over hostile
  values, with permanent regressions and mutation-gate coverage.

### Known limitations

METTLE produces probabilistic behavioral evidence. A passing result does not
prove identity, substrate, consciousness, freedom, agency, safety, governance,
operator identity, or authorization suitability. Relays, source-aware solvers,
model-assisted humans, evaluator error, and imitation remain possible. Human
accessibility, rights-cleared fairness evaluation, independent protocol and
cryptographic review, and destructive recovery drills retain their separate
evidence and authority requirements.

## [0.4.7]

### Credential schema

Credential schema `1.1` and suite policy `2026-08-14` remain unchanged. This
patch does not rotate signing keys or alter credential acceptance semantics.

### Suite policy

Challenge generation, scoring, tier eligibility, and the seven reviewed MCP
tools remain unchanged from `0.4.6`.

### Public key changes

No signing key or discovery format rotation is included. Production key
identity remains independently verifiable through the published discovery
surface and deployment receipts.

### Compatibility

The package remains compatible with Python 3.10 through 3.14. No API, CLI, or
MCP surface changes. The server card and package version advance together to
`0.4.7`.

### Dependencies

* Advance the production resolution to anthropic `0.122.0` and
  typing-inspection `0.4.4`, and the development toolchain to ruff `0.16.3`.
  The reproducibility gate rebuilt byte-identical artifacts on both runners.
* Pin the packaging backend at setuptools `84.0.0`. The exact-pin assertion in
  `test_distribution_backend_is_exactly_pinned` moved in the same commit, so
  the backend still cannot advance without review.
* Advance the pinned GitHub Actions across all five workflows, and the design
  linter to impeccable `3.6.0`.

### Known limitations

METTLE produces probabilistic behavioral evidence. A passing result does not
prove identity, substrate, consciousness, freedom, agency, safety, governance,
operator identity, or authorization suitability. Relays, source-aware solvers,
model-assisted humans, evaluator error, and imitation remain possible. Human
accessibility, rights-cleared fairness evaluation, independent protocol and
cryptographic review, and destructive recovery drills retain their separate
evidence and authority requirements.

## [0.4.6]

### Credential schema

Credential schema `1.1` and suite policy `2026-08-14` remain unchanged. This
patch does not rotate signing keys or alter credential acceptance semantics.

### Suite policy

Challenge generation, scoring, tier eligibility, and the seven reviewed MCP
tools remain unchanged from `0.4.5`.

### Public key changes

No signing key or discovery format rotation is included. Production key
identity remains independently verifiable through the published discovery
surface and deployment receipts.

### Compatibility

The package remains compatible with Python 3.10 through 3.14. No API, CLI, or
MCP surface changes. The server card and package version advance together to
`0.4.6`.

### Maintenance

* Restrict Dependabot's pip ecosystem to declared dependencies. The compiled
  locks were being read as manifests, and the transitive `pydantic-core` pin
  was raised to a release belonging to an unpublished pydantic, which left the
  production lock unresolvable and failed four jobs at dependency install.
  pip-compile owns the closure; CI continues to pip-audit every lock file, so
  transitive advisory coverage is unchanged.
* Read either Font Awesome stylesheet dialect when vendoring the subset fonts.
  Version 7 declares a glyph as the `--fa` custom property rather than
  `content`, and ships the outlines as WOFF2 without TrueType. Both readings
  resolve every icon the site uses to identical codepoints, and the 6.5.1
  output is unchanged byte for byte.
* Advance the vendored browser assets to Font Awesome Free 7.3.1. The
  stylesheet and all four subset fonts are smaller than the 6.5.1 assets they
  replace, and no icon changes identity.

### Known limitations

METTLE produces probabilistic behavioral evidence. A passing result does not
prove identity, substrate, consciousness, freedom, agency, safety, governance,
operator identity, or authorization suitability. Relays, source-aware solvers,
model-assisted humans, evaluator error, and imitation remain possible. Human
accessibility, rights-cleared fairness evaluation, independent protocol and
cryptographic review, and destructive recovery drills retain their separate
evidence and authority requirements.

## [0.4.5]

### Credential schema

Credential schema `1.1` and suite policy `2026-08-14` remain unchanged. This
patch does not rotate signing keys or alter credential acceptance semantics.

### Suite policy

Challenge generation, scoring, tier eligibility, and the seven reviewed MCP
tools remain unchanged from `0.4.4`.

### Public key changes

No signing key or discovery format rotation is included. Production key
identity remains independently verifiable through the published discovery
surface and deployment receipts.

### Compatibility

The package remains compatible with Python 3.10 through 3.14. The public MCP
transport now handles both the documented `/mcp` path and `/mcp/` on the
existing TLS connection, without requiring clients to follow a redirect. The
server card and package version advance together to `0.4.5`.

### Security

* Normalize the bare MCP path inside the ASGI application. Starlette previously
  constructed a slash-canonicalization redirect from the proxy-facing HTTP
  scheme, which produced an `http://` downgrade location at the live Render
  endpoint. Clients that correctly refused the downgrade could not initialize.
* Add a real-socket MCP initialize and `tools/list` regression test using the
  bare path, plus an authentication-boundary assertion that the path never
  redirects before bearer validation.
* Retain the successful `v0.4.4` proxy-identity proof: 60 credential-status
  requests returned HTTP 200 and request 61 returned HTTP 429 despite 61
  distinct caller-supplied `X-Forwarded-For` values. This patch does not change
  that API boundary.

### Known limitations

METTLE produces probabilistic behavioral evidence. A passing result does not
prove identity, substrate, consciousness, freedom, agency, safety, governance,
operator identity, or authorization suitability. Relays, source-aware solvers,
model-assisted humans, evaluator error, and imitation remain possible. Human
accessibility, rights-cleared fairness evaluation, independent protocol and
cryptographic review, and destructive recovery drills retain their separate
evidence and authority requirements.

## [0.4.4]

### Credential schema

Credential schema `1.1` and suite policy `2026-08-14` remain unchanged. This
patch does not rotate signing keys or alter credential acceptance semantics.

### Suite policy

Challenge generation, scoring, tier eligibility, and the seven reviewed MCP
tools remain unchanged from `0.4.3`.

### Public key changes

No signing key or discovery format rotation is included. Production key
identity remains independently verifiable through the published discovery
surface and deployment receipts.

### Compatibility

The package remains compatible with Python 3.10 through 3.14. API and MCP
clients require no changes. The server card and package version advance
together to `0.4.4`.

### Security

* Resolve the Cloudflare visitor identity only after Uvicorn has authenticated
  the Render ingress hop and reduced the forwarded chain to a published
  Cloudflare address. This keeps caller-supplied forwarding headers from
  selecting a quota identity while preventing rotating Cloudflare edges from
  bypassing per-caller budgets.
* Record the failed `v0.4.3` live proxy proof explicitly. The release received
  61 successful credential-status requests because access logs identified
  rotating Cloudflare edges as the caller. Closure therefore moves to the exact
  `v0.4.4` deployment and repeated 61-request proof.

### Known limitations

METTLE produces probabilistic behavioral evidence. A passing result does not
prove identity, substrate, consciousness, freedom, agency, safety, governance,
operator identity, or authorization suitability. Relays, source-aware solvers,
model-assisted humans, evaluator error, and imitation remain possible. Human
accessibility, rights-cleared fairness evaluation, independent protocol and
cryptographic review, and destructive recovery drills retain their separate
evidence and authority requirements.

## [0.4.3]

### Credential schema

Credential schema `1.1` and suite policy `2026-08-14` remain unchanged. This
patch does not rotate signing keys or alter credential acceptance semantics.

### Suite policy

Challenge generation, scoring, tier eligibility, and the seven reviewed MCP
tools remain unchanged from `0.4.2`.

### Public key changes

No signing key or discovery format rotation is included. Production key
identity remains independently verifiable through the published discovery
surface and deployment receipts.

### Compatibility

The package remains compatible with Python 3.10 through 3.14. API and MCP
clients require no changes. The server card and package version advance
together to `0.4.3`.

### Runtime and supply chain

Render proxy trust is restricted to the provider ingress peer network. Uvicorn
now walks forwarded address chains from right to left and rejects
caller-prepended identities instead of trusting every forwarded hop. A live
`0.4.2` probe demonstrated that the wildcard allowed spoofed values to evade
the credential-status limiter, and this release adds a provider-shaped
regression test for both trusted-ingress and untrusted-direct peers.

The exact `0.4.2` API, MCP service, and holder candidate reached Render after
database and Redis URLs were moved to verified TLS with provider-egress-only
datastore ingress. The promotion and post-deploy drift receipts are attached to
the `0.4.2` GitHub Release. This patch preserves those controls and changes only
the proxy trust boundary plus synchronized version metadata.

### Known limitations

METTLE produces probabilistic behavioral evidence. A passing result does not
prove identity, substrate, consciousness, freedom, agency, safety, governance,
operator identity, or authorization suitability. Relays, source-aware solvers,
model-assisted humans, evaluator error, and imitation remain possible. Human
accessibility, rights-cleared fairness evaluation, independent protocol and
cryptographic review, and destructive recovery drills retain their separate
evidence and authority requirements.

## [0.4.2]

### Credential schema

Credential schema `1.1` adds a deterministic revocable identifier, an issuer
status endpoint descriptor, and an explicit self-asserted marker for a supplied
entity identifier to every newly issued Ed25519 credential. Portable acceptance
requires a fresh issuer-signed status receipt. Schema `1.0`, suite policy
`2026-08-12`, and version-omitting envelopes are rejected as an urgent security
exception because they were issued under the solver-exposed policy. Presence
envelopes are rejected by generic portable verifiers and require a fresh live
holder presentation.

### Suite policy

Suite policy `2026-08-14` enforces server-observed time limits in authenticated
sessions, keeps future novel-reasoning rounds and expected answers on the
server, requires the configured final-round accuracy, and excludes supplemental
or self-assertion-only observations from credential tier calculation. Selecting
Suite 12 now requires explicit per-session acknowledgement that candidate
responses are sent to Anthropic. The retired one-step operator commitment is no
longer accepted.

### Public key changes

No signing key or discovery format rotation is included. Discovery lists only
the current schema and suite-policy versions that the verifier accepts.
Production key identity remains a separate deployment receipt.

### Compatibility

This is a deliberate breaking security release. `POST /api/badge/verify` is the
only badge verification operation; the credential-bearing GET path is removed.
Session creation rejects the retired operator commitment field. Public HTTP MCP
requests require a caller-owned key and enforce Host, Origin, content type,
per-caller quota, global authentication budget, bounded principal state, and
concurrency controls. Credential status requests are rate-limited before
database lookup and signing. The seven reviewed MCP tool names and Python 3.10
through 3.14 support remain unchanged. Validation-error details
retain `type`, `loc`, and `msg`, while raw rejected `input` and validator `ctx`
fields are removed to prevent request-content reflection.

### Runtime and supply chain

The `v0.4.1` workflow passed validation, provider drift, reproducibility, and
published source-bound artifacts to PyPI. Public artifact verification and the
installed MCP smoke then passed, but the Official MCP Registry rejected the
124-character discovery description against its 100-character limit. GitHub
Release publication and Render promotion were consequently skipped. This patch
uses a validated 99-character description and runs the pinned Official MCP
publisher's authoritative validation before any future PyPI publication.

The `v0.4.0` tag reached GitHub, but its release workflow was rejected before
any job started because the reusable CI caller did not grant its nested Rust
audit job permission to publish checks. No package, registry entry, GitHub
Release, or Render deployment was created by that attempt. This patch grants
`checks: write` only to the reusable validation caller and preserves the failed
tag rather than moving it.

The API, MCP service, and holder disable mutable-branch auto-deployment. Runtime
state, quotas, revocation, administrator authorization, and retention health use
durable fail-closed authority. Release dependencies are hash locked, release
evidence is rebound to final artifacts, and public PyPI bytes must match the
independent source-built receipt before installation or execution under OIDC
authority. Render drift covers exact secret values and holder managed secret
files, and an in-flight promotion is rollback-bookkept before polling. The
container base is digest pinned, and the public container runs as an
unprivileged fixed user. Production Redis forces certificate and hostname
verification. Database schema migration 3 preserves both current and historical
double-digest lookup aliases, while ambiguity fails closed. Signed legacy badges
become durable in PostgreSQL before Redis publication and cannot be erased or
replaced by compensation.

### Known limitations

METTLE produces probabilistic behavioral evidence. A passing result does not
prove identity, substrate, consciousness, freedom, agency, safety, governance,
operator identity, or authorization suitability. Relays, source-aware solvers,
model-assisted humans, evaluator error, and imitation remain possible. Human
accessibility, rights-cleared fairness evaluation, independent protocol and
cryptographic review, destructive recovery drills, provider TLS configuration,
proxy identity, deployed source identity, and key publication require separate
receipts before their corresponding claims may be closed.

## [0.3.2]

### Credential schema

Credential schema `1.0` and suite policy `2026-08-12` remain unchanged.
This release repairs package ownership metadata for registry publication.

### Suite policy

Challenge generation, tier ranges, scoring, and credential semantics remain
unchanged from `0.3.1`.

### Public key changes

No signing key or discovery format change is included. Deployed key identity is
verified separately from package publication.

### Compatibility

The package remains compatible with Python 3.10 through 3.14 and exposes the
same seven reviewed MCP tools. The package README now carries the exact
ownership marker required by the Official MCP Registry. Package, API, and
registry versions advance together to `0.3.2`.

### Known limitations

PyPI `0.3.1` remains a functional package release, but its immutable description
lacks the ownership marker now required for Official MCP Registry publication.
Registry consumers should use `0.3.2`. The broader probabilistic, operational,
human review, rights, and independent review limitations documented for
`0.3.1` remain in force.

## [0.3.1]

### Credential schema

Credential schema `1.0` and suite policy `2026-08-12` are unchanged. This is a
distribution and operations hardening release.

### Suite policy

Challenge generation, tier ranges, scoring, and credential semantics are
unchanged from `0.3.0`.

### Public key changes

No signing-key or discovery-format change is included. Deployed key identity is
verified separately from package publication.

### Compatibility

The package remains compatible with Python 3.10 through 3.14. The public wheel
contains the seven reviewed MCP tools and omits the removed automatic solver.
The Official MCP Registry manifest points to this successor package version.

### Runtime and operations

Release distributions now derive timestamps from the source commit and
normalize source-archive ordering, ownership, modes, and timestamps. Two clean
Linux builders and one clean macOS builder must produce byte-identical wheel and
source-distribution files before publication. A read-only Render gate compares
the live API and MCP services with the reviewed repository configuration while
reducing secret values to presence checks.

### Known limitations

METTLE is a probabilistic behavioral gate. A passing credential does not prove
identity, consciousness, safety, autonomy, personhood, or operator
trustworthiness. Destructive production failover and restore drills, human
accessibility review, rights-cleared held-out fairness evaluation, and
independent protocol, cryptographic, privacy, adversarial ML, and bilateral
reviews require evidence outside repository automation.

## [0.3.0]

### Credential schema

Credential schema `1.0` names the schema and suite policy in newly issued
quick badges and Ed25519 credentials. Explicit unknown versions fail closed.
Historical unversioned Ed25519 credentials retain their original verification
behavior until their signed expiry.

### Suite policy

Suite policy `2026-08-12` expands public speed math, token prediction, and
instruction following generators to remove small reusable corpora. Tier ranges
remain contiguous and unchanged.

### Public key changes

The public discovery response now exposes an active Ed25519 key plus optional
verify-only overlap keys. The package does not assert a production fingerprint.
A production key publication receipt remains required before deployment
acceptance.

### Compatibility

The package declares Python 3.10 and later. CI smokes Python 3.10 through 3.14.
Versioned signed fixtures cover Python, JavaScript, and Rust canonicalization,
Unicode, expiry, tampering, and unsupported policy versions. The OpenAPI v1
snapshot has a conservative breaking-change check and a schema-generated client
smoke.

### Runtime and operations

The Vault-backed holder now renews its scoped periodic token from a
service-owned background task, including while signing traffic is idle. Renewal
uses the existing pinned TLS and bounded-response path, retries transient
failures without exposing provider diagnostics, and is cancelled and awaited
during graceful shutdown.

### Known limitations

METTLE is a probabilistic behavioral gate. A passing credential does not prove
identity, consciousness, safety, autonomy, personhood, or operator
trustworthiness. Production Redis and PostgreSQL failover, deployed edge
headers, staging consumer verification, production signing-key publication,
human accessibility review, and independent protocol review require receipts
outside this repository.
