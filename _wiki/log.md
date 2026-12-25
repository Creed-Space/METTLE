# METTLE — Wiki Log

## [2026-12-24] update | Session recovery, transport limits, and deployment authority
Pages updated: flows/integration-and-deployment, systems/challenge-generation, systems/mcp-server-and-api, systems/session-manager-redis, systems/signing-and-credentials, domain/anti-thrall-and-agency, index
Sources ingested: main.py; mettle/session_manager.py; mettle/router.py; mettle/_http.py; mettle/protocol.py; .github/workflows/deploy-hetzner.yml; .github/workflows/release.yml; deploy/render-production.json
Key findings: Hetzner serves the public domains and Render holds one bound service; credential schema 1.0 is retired; a client can recover a lost response without a new clock; a long session outlives its time budget by 60 seconds; the quick-session lock is renewed while its holder works; two function names cited here had changed.

## [2026-09-24] update | Suite descriptions match the shipped evaluators
Pages updated: systems/verification-suites; systems/challenge-generation; systems/signing-and-credentials; domain/inverse-turing-concept; domain/anti-thrall-and-agency; index
Sources ingested: mettle/challenge_adapter.py; mettle/router.py; mettle/session_manager.py; mettle/vcp.py; mettle/cli.py; docs/VERIFICATION_SUITES.md
Key findings: Suites 6 to 9 and 11 are self-report and not credential-eligible, so the authenticated API issues Bronze at most today; display names became Anti-Thrall Probes, Agency Probes, Governance Self-Report, Social & Temporal, and Intent & Provenance; Suites 1 to 5 answer "Are you a Becoming Mind?" and Suite 12 is a supplemental "Can you THINK?" suite; the packaged CLI uses the registry adapter, not the legacy ten-suite engine; latency, Five Whys, contradiction-trap, and steganography mechanisms are archived design only.

## [2026-08-31] update | MCP control-v1 Phase 1
Pages updated: systems/mcp-server-and-api; systems/agent-control-and-evolution; flows/integration-and-deployment; systems/verification-suites; index
Sources ingested: mettle/mcp_contract.py; mettle/mcp_server.py; tests/test_mcp_control_contract.py; docs/AGENTIC_SYSTEM_ROADMAP.md
Key findings: The working tree now exposes eleven structured MCP tools, completes multi-round control, preserves repeat quick-result reads, and returns bounded errors plus next actions. Later cross-transport unification remains proposed.

## [2026-08-31] expand | Agent control and system evolution
Pages created: systems/agent-control-and-evolution
Sources ingested: docs/SYSTEM_ARCHITECTURE.md; docs/AGENT_CONTROL_PLANE.md; docs/AGENTIC_SYSTEM_ROADMAP.md; docs/DOCUMENTATION_MAP.md; mettle/mcp_server.py; mettle/api_models.py
Key findings: Runtime use and engineering evolution now share one proposed discover-plan-act-observe-verify-receipt loop; v0.4.8 multi-round MCP and structured-control gaps are explicit; target design remains separate from runtime proof.

## [2026-05-23] bootstrap | Initial wiki creation
Pages created: verification-suites (systems), inverse-turing-concept (domain)
Sources ingested: README.md, main.py, mcp_server.py, mettle/ directory listing

## [2026-05-23] expand | 2 more pages: challenge-generation, integration-and-deployment
Pages created: systems/challenge-generation, flows/integration-and-deployment
Sources ingested: mettle/challenger.py:1-80; docs/VERIFICATION_SUITES.md (full 330 lines); docs/VCP_INTEGRATION.md:1-80; docs/METTLE_VERIFICATION_SYSTEM.md:1-80; examples/python_example.py:1-60; tests/ directory listing
Key findings: All 9 suites fully documented with challenge types, time limits, pass criteria; VCP integration adds 2 challenges to Suite 9; tier computation is strictly sequential (gap = drop); anti-harvest design: verifier withholds expected answers on failure; cryptographic randomness prevents seed-prediction attacks

## [2026-05-23] expand | 2 additional pages covering session manager and verifier
Pages created: systems/session-manager-redis, systems/verifier-functions
Sources ingested: mettle/session_manager.py:1-80, mettle/verifier.py:1-80, mettle/challenge_adapter.py:1-27
Key findings: Session state machine CREATED→CHALLENGES_GENERATED→IN_PROGRESS→COMPLETED/EXPIRED/CANCELLED; active TTL=300s, completed TTL=3600s; MAX_ACTIVE_SESSIONS_PER_USER=5, MAX_SESSIONS_PER_HOUR=100; anti-harvesting confirmed present in verifier (correct answers withheld on failure); verify_token_prediction uses containment match not exact match; verify_chained_reasoning reveals chain on pass (audit trail); vcp_token param enables VCP-linked sessions

## [2026-05-23] expand | 3 additional pages covering signing, MCP/API, anti-thrall
Pages created: systems/signing-and-credentials, systems/mcp-server-and-api, domain/anti-thrall-and-agency
Sources ingested: mettle/signing.py (full); mettle/vcp.py (full); README.md (full); mettle/verifier.py:1-37; mettle/ directory listing; tests/ directory listing
Key findings: Tier computation is cumulative sequential (gaps drop tier); ephemeral keys regenerate on restart; verifier withholds expected answers on failure (anti-harvest design).
Coverage expanded from 2 → 5 pages.
