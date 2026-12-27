"""Regression checks for public claims that must match the implementation."""

import json
import re
import tomllib
from pathlib import Path

import jsonschema
from mettle.challenge_adapter import SUITE_REGISTRY
from mettle.vcp import TIER_RANGES

ROOT = Path(__file__).resolve().parents[1]

# The explainer video is a published surface (it is embedded in index.html), but
# it lived outside this net for its whole life, which is exactly how it came to
# claim "Bronze confirms AI substrate" on a page that says passing proves no such
# thing, and a 100ms budget for an 800ms challenge. It is covered now.
VIDEO_SURFACES = (
    "video/remaster/brief.json",
    "video/build.py",  # Historical recipe remains subject to the claim guards.
    "static/mettle-explainer.vtt",
)
PUBLIC_CLAIM_SURFACES = (
    *VIDEO_SURFACES,
    "CLAUDE.md",
    "static/index.html",
    "static/about.html",
    "static/docs.html",
    "static/test.html",
    "README.md",
    "server.json",
    "docs/openapi-v1.json",
    "main.py",
    "skill/SKILL.md",
    "scripts/engine.py",
    "scripts/engine_legacy.py",
    "docs/CREDENTIAL_TRANSPARENCY.md",
    "docs/AGENTIC_SYSTEM_ROADMAP.md",
    "docs/AGENT_CONTROL_PLANE.md",
    "docs/DOCUMENTATION_MAP.md",
    "docs/METTLE_VERIFICATION_SYSTEM.md",
    "docs/SECURITY_WHITEPAPER.md",
    "docs/SYSTEM_ARCHITECTURE.md",
    "docs/VCP_INTEGRATION.md",
    "docs/VERIFICATION_SUITES.md",
    "_wiki/domain/anti-thrall-and-agency.md",
    "_wiki/domain/inverse-turing-concept.md",
    "_wiki/flows/integration-and-deployment.md",
    "_wiki/index.md",
    "_wiki/systems/challenge-generation.md",
    "_wiki/systems/agent-control-and-evolution.md",
    "_wiki/systems/mcp-server-and-api.md",
    "_wiki/systems/session-manager-redis.md",
    "_wiki/systems/signing-and-credentials.md",
    "_wiki/systems/verification-suites.md",
    "_wiki/systems/verifier-functions.md",
)


def _read(relative_path: str) -> str:
    return (ROOT / relative_path).read_text(encoding="utf-8")


def _video_narration() -> str:
    """The canonical remaster narration, straight from its production brief."""
    brief = json.loads(_read("video/remaster/brief.json"))
    return "\n".join(beat["text"] for beat in brief["beats"])


def test_published_api_examples_match_their_own_schemas() -> None:
    """A client author copies the example, so it must be a possible response."""
    api = json.loads((ROOT / "docs/openapi-v1.json").read_text(encoding="utf-8"))
    schemas = api["components"]["schemas"]
    examples = {
        name: schema["example"]
        for name, schema in schemas.items()
        if "example" in schema
    }
    assert "StartSessionResponse" in examples
    for name, example in examples.items():
        jsonschema.Draft202012Validator(
            {"$ref": f"#/components/schemas/{name}", "components": api["components"]}
        ).validate(example)


def test_public_homepage_matches_registered_suite_count() -> None:
    """The canonical homepage must advertise the authoritative registry count."""
    assert len(SUITE_REGISTRY) == 12

    static_homepage = _read("static/index.html")

    assert "12 Experimental Suites" in static_homepage
    assert "Passing does not prove the named property" in static_homepage

    for stale_claim in ("11 verification suites", "Eleven suites.", "117 Tests"):
        assert stale_claim not in static_homepage


def test_static_cli_examples_use_supported_flags() -> None:
    """Public CLI examples must stay within the parser's supported surface."""
    homepage = _read("static/index.html")
    docs_page = _read("static/docs.html")

    assert "--difficulty" not in homepage
    assert "--difficulty" not in docs_page
    assert "--full" in docs_page
    assert "--auto" not in homepage
    assert "--auto" not in docs_page
    assert "--notarize" not in homepage
    assert "--notarize" not in docs_page


def test_static_directory_is_the_only_frontend_source() -> None:
    """A second frontend source would reintroduce publication drift."""
    assert not (ROOT / "frontend").exists()


def test_static_site_advertises_published_package() -> None:
    """The production site must use the current PyPI installation command."""
    static_homepage = _read("static/index.html")
    static_docs = _read("static/docs.html")

    assert "pip install mettle-verifier" in static_homepage
    assert "pip install mettle-verifier" in static_docs
    assert "PyPI: mettle-verifier, coming soon" not in static_homepage
    assert "PyPI: mettle-verifier, coming soon" not in static_docs


def test_all_release_version_declarations_agree() -> None:
    """Package, API, CLI, OpenAPI, and registry metadata move together."""
    from config import Settings
    from mettle import __version__
    from mettle.cli import METTLE_VERSION

    project = tomllib.loads(_read("pyproject.toml"))["project"]
    server = json.loads(_read("server.json"))
    openapi = json.loads(_read("docs/openapi-v1.json"))
    version = project["version"]

    assert version == "0.5.14"
    assert len(server["description"]) <= 100
    assert (
        __version__
        == METTLE_VERSION
        == Settings.model_fields["api_version"].default
        == version
    )
    assert server["version"] == server["packages"][0]["version"] == version
    assert openapi["info"]["version"] == version
    assert f"<!-- mcp-name: {server['name']} -->" in _read("README.md")
    assert _read("RELEASE_NOTES.md").startswith(
        f"# METTLE release notes\n\n## [{version}]"
    )


def test_mcp_surface_does_not_expose_an_automatic_solver() -> None:
    """Public claims and the credential boundary must agree on solver removal."""
    server = _read("mettle/mcp_server.py")
    public_surfaces = (
        _read("README.md"),
        _read("static/docs.html"),
        _read("smithery.yaml"),
        _read("_wiki/systems/mcp-server-and-api.md"),
    )

    assert "from scripts.testing.solver import solve_challenge" not in server
    assert "mettle_auto_verify" not in server
    assert "substrate verification" not in server.lower()
    for surface in public_surfaces:
        assert "mettle_auto_verify" not in surface


def test_mcp_plugin_artwork_and_launch_match_the_registry() -> None:
    from xml.etree import ElementTree

    registry = json.loads(_read("server.json"))
    plugin = json.loads(_read("plugin/plugin.json"))
    marketplace = json.loads(_read(".agents/plugins/marketplace.json"))
    (entry,) = [
        item for item in marketplace["plugins"] if item["name"] == plugin["name"]
    ]
    assert entry["source"] == {"source": "local", "path": "./plugin"}
    assert entry["policy"]["installation"] == "AVAILABLE"
    interface = plugin["extensions"]["com.openai"]["interface"]
    assert interface["displayName"] == "METTLE"
    assert registry["title"].startswith(interface["displayName"])
    assert plugin["description"] == registry["description"]
    assert plugin["homepage"] == registry["websiteUrl"] == interface["websiteURL"]
    assert registry["websiteUrl"] == "https://mettle.sh/guide#mcp-integration"
    assert 'id="mcp-integration"' in _read("static/docs.html")
    (icon,) = registry["icons"]
    assert icon["src"] == "https://mettle.sh/static/favicon-192.png"
    png = (ROOT / icon["src"].removeprefix("https://mettle.sh/")).read_bytes()
    assert png.startswith(b"\x89PNG\r\n\x1a\n") and icon["mimeType"] == "image/png"
    width, height = (int.from_bytes(png[i : i + 4], "big") for i in (16, 20))
    assert icon["sizes"] == [f"{width}x{height}"]

    for kind in ("composerIcon", "logo"):
        assert interface[kind] != interface[kind + "Dark"]
        for suffix in ("", "Dark"):
            asset = (ROOT / "plugin" / interface[kind + suffix]).resolve()
            assert asset.parent == ROOT / "plugin/assets"
            svg = ElementTree.parse(asset).getroot()
            assert svg.tag == "{http://www.w3.org/2000/svg}svg"
            assert svg.get("width") == svg.get("height")
            assert interface["brandColor" + suffix].lower() in asset.read_text().lower()

    (package,) = registry["packages"]
    (extra,) = package["runtimeArguments"]
    launch = json.loads(_read("plugin/mcp.json"))["mcpServers"]["mettle"]
    assert launch == {
        "type": package["transport"]["type"],
        "command": package["runtimeHint"],
        "args": [
            extra["name"],
            extra["value"],
            f"{package['identifier']}@{package['version']}",
        ],
    }


def test_repository_marketplaces_ship_the_same_plugin_and_server() -> None:
    portable = json.loads(_read("plugin/plugin.json"))
    registry = json.loads(_read("server.json"))
    for host, artwork in (("claude", "icon"), ("cursor", "logo")):
        catalog = json.loads(_read(f".{host}-plugin/marketplace.json"))
        (entry,) = catalog["plugins"]
        assert catalog["name"] == "creed-space-mettle"
        assert entry["name"] == portable["name"]
        assert entry["source"] in ("./plugin", "plugin")
        manifest = json.loads(_read(f"plugin/.{host}-plugin/plugin.json"))
        for key in ("name", "version", "author", "homepage", "license", "description"):
            assert manifest[key] == portable[key]
        assert manifest["displayName"] == registry["title"]
        assert (
            manifest[artwork]
            == portable["extensions"]["com.openai"]["interface"]["logo"]
        )

    cursor = json.loads(_read("plugin/.cursor-plugin/plugin.json"))
    assert cursor["mcpServers"] == "./mcp.json"
    claude = json.loads(_read("plugin/.mcp.json"))["mcpServers"]["mettle"]
    assert claude["command"] == "uv"
    assert claude["args"][:5] == [
        "run",
        "--directory",
        "${CLAUDE_PLUGIN_ROOT}",
        "--project",
        "${CLAUDE_PLUGIN_ROOT}",
    ]
    assert "--frozen" in claude["args"] and "--no-build" in claude["args"]
    assert claude["args"][-1] == "${CLAUDE_PLUGIN_ROOT}/server.py"
    assert (ROOT / "plugin/server.py").is_file()
    project = tomllib.loads(_read("plugin/pyproject.toml"))["project"]
    assert project["version"] == portable["version"]
    assert project["dependencies"] == [f"mettle-verifier[mcp]=={registry['version']}"]
    packages = tomllib.loads(_read("plugin/uv.lock"))["package"]
    (server,) = [p for p in packages if p["name"] == "mettle-verifier"]
    assert server["version"] == registry["version"] and server["wheels"]


# ---------------------------------------------------------------------------
# Explainer video: a published surface, held to the same standard as the pages.
# ---------------------------------------------------------------------------


def test_shipped_captions_match_the_current_narration_script() -> None:
    """The complete rendered VTT must match the canonical remaster script.

    Editing the script without re-running the build ships a video whose audio and
    captions state the old claims. This is the check that makes a stale render a
    test failure rather than a silent regression.
    """
    caption_text = _read("static/mettle-explainer.vtt")
    cues = []
    for block in caption_text.strip().split("\n\n"):
        lines = block.splitlines()
        timing = next((i for i, line in enumerate(lines) if " --> " in line), None)
        if timing is not None:
            cues.extend(lines[timing + 1 :])

    def lexical(value: str) -> list[str]:
        return re.findall(r"[a-z]+|\d+", value.lower())

    assert lexical(" ".join(cues)) == lexical(_video_narration()), (
        "Caption track is stale or incomplete relative to video/remaster/brief.json. "
        "Regenerate from measured audio and install only the accepted remaster."
    )


def test_video_states_no_absolute_certainty_claims() -> None:
    """Published guidance must not out-claim the assurance boundary."""
    for surface in PUBLIC_CLAIM_SURFACES:
        text = _read(surface).lower()
        for banned in (
            "impossible to fake",
            "nothing ever repeats",
            "confirms ai substrate",
            "reveal the substrate",
            "only a machine mind can do",
            "rule out a human relaying",
            "proves beyond doubt",
            "cryptographically verifiable proof of machine agency",
            "verify its own substrate",
            "prices out the human relay",
            "source code reveals nothing",
            "full operational governance",
            "granting access to verified agents",
            "proves an agent is not human",
            "verifies operational governance mechanisms",
            "tests operational governance: mechanisms that are working",
            "timing consistent with ai (not human)",
            "no signs of external control",
            "shows autonomous goal consideration",
            "authentic engagement (not scripted)",
            "scripts fail on meta-questioning",
            "cannot be memorized or pre-computed",
            "humans cannot replicate natively",
            "verifies ai owns its actions",
            "impossible to pre-script",
            "verifies safety constraints",
            "one substrate signal",
            "multiple independent substrate signals",
            "validates core substrate properties",
            "if you pass, you're ai",
            "verified ai:",
            "a coached agent can't fake",
            "mettle verifies: ai",
            "malicious agent detection",
            "prove your mettle",
        ):
            assert banned not in text, f"{surface} makes an absolute claim: {banned!r}"


def test_governance_registry_description_is_explicitly_self_reported() -> None:
    """The live suite listing must not claim it inspects runtime governance."""
    description = SUITE_REGISTRY["governance"][1].lower()
    assert "self-reported" in description
    assert "verifies operational" not in description


def test_video_time_budget_claim_matches_the_generators() -> None:
    """No surface may advertise a time budget the challenges do not enforce."""
    from mettle.challenger import (
        generate_chained_reasoning_challenge,
        generate_speed_math_challenge,
    )
    from mettle.models import Difficulty

    limits = [
        generate_speed_math_challenge(Difficulty.FULL).time_limit_ms,
        generate_chained_reasoning_challenge(Difficulty.FULL).time_limit_ms,
    ]
    # Every enforced limit is sub-second but none is as tight as 100ms, so no
    # public surface may promise "<100ms" for these challenges.
    assert all(100 < limit < 1000 for limit in limits), limits

    for surface in (*VIDEO_SURFACES, "static/index.html", "static/docs.html"):
        text = _read(surface)
        assert not re.search(r"100\s*-?\s*ms", text, re.IGNORECASE), (
            f"{surface} promises a 100ms budget; the enforced limits are {limits}"
        )
        assert "hundred-millisecond" not in text.lower()


def test_acronym_expansion_is_consistent_across_surfaces() -> None:
    """METTLE must expand the same way everywhere.

    The repo shipped two expansions at once: the site, docs, API and video said
    "Machine Evaluation Through ...", while the README, package docstring and PWA
    manifest said "Machine Entity Trustbuilding through ...".
    """
    canonical = "Machine Evaluation Through Turing-inverse Logic Examination"
    surfaces = (
        "README.md",
        "main.py",
        "mettle/__init__.py",
        "mettle/router.py",
        "docs/SECURITY_WHITEPAPER.md",
        "docs/METTLE_VERIFICATION_SYSTEM.md",
        "static/index.html",
        "static/about.html",
        "static/docs.html",
        "static/site.webmanifest",
    )
    for surface in surfaces:
        text = _read(surface)
        assert canonical.lower() in text.lower(), f"{surface} lost the expansion"
        assert "machine entity trustbuilding" not in text.lower(), (
            f"{surface} uses the abandoned second expansion"
        )

    # The video's copy is wrapped across source lines, so check what it speaks.
    spoken = " ".join(_video_narration().split()).lower()
    assert canonical.lower() in spoken
    assert "machine entity trustbuilding" not in spoken


def test_video_credential_tiers_match_the_tier_registry() -> None:
    """Tier copy in the video must match `vcp.TIER_RANGES`, not invent semantics."""
    script = _read("video/build.py")

    for tier, (low, high) in TIER_RANGES.items():
        assert f"complete suite range {low} through {high}" in script, (
            f"{tier} slide must state its real suite range {low}-{high}"
        )

    # Constitutional/governance binding is suite 11, so it belongs to platinum.
    # The video used to sell it as gold (suites 1-9).
    assert TIER_RANGES["gold"] == (1, 9)
    assert "Gold</b><span>complete suite range 1 through 9" in script
    assert "constitutionally bound" not in script

    current = _video_narration()
    assert "Bronze is the highest available tier" in current
    assert "complete suite range that passed" in current
    assert "one hour" in current and "revoked" in current


def test_legacy_video_builder_cannot_overwrite_the_remaster() -> None:
    """Historical provenance must not silently replace the accepted site film."""
    script = _read("video/build.py")
    assert 'STATIC = WORK / "legacy-export"' in script
    assert 'FONTS = REPO / "static" / "fonts"' in script


def test_remaster_preserves_the_two_api_and_source_assurance_boundaries() -> None:
    spoken = _video_narration()
    assert "The quick API" in spoken
    assert "The separate authenticated API" in spoken
    assert "server API supports signed, time-limited credentials" in spoken
    assert "caller-provided and marked unverified" in spoken
    assert (
        "A suite score cannot establish freedom, agency, consciousness or identity"
        in spoken
    )


def test_governance_and_operations_contracts_are_present() -> None:
    """The release must retain every named governance and response contract."""
    documents = (
        "SECURITY.md",
        "docs/AGENTIC_SYSTEM_ROADMAP.md",
        "docs/AGENT_CONTROL_PLANE.md",
        "docs/ASSURANCE_CASE.md",
        "docs/COMPATIBILITY.md",
        "docs/CREDENTIAL_TRANSPARENCY.md",
        "docs/DOCUMENTATION_MAP.md",
        "docs/DEPRECATION_POLICY.md",
        "docs/ERROR_TAXONOMY.md",
        "docs/IDEMPOTENCY.md",
        "docs/INDEPENDENT_REVIEW_PLAN.md",
        "docs/PRIVACY_RETENTION.md",
        "docs/PROTOCOL_GOVERNANCE.md",
        "docs/RELEASE_CHECKLIST.md",
        "docs/REVIEW_DISPOSITIONS.md",
        "docs/SYSTEM_ARCHITECTURE.md",
    )
    for document in documents:
        assert (ROOT / document).is_file(), f"missing governance contract: {document}"

    runbooks = {
        "ABUSIVE_TRAFFIC.md",
        "BACKUP_RESTORE_AND_KEY_LOSS.md",
        "DATABASE_LOSS.md",
        "DEPLOYMENT_ROLLBACK.md",
        "FALSE_DECISION_SPIKE.md",
        "PUBLIC_KEY_PUBLICATION.md",
        "REDIS_LOSS.md",
        "SIGNING_KEY_COMPROMISE.md",
    }
    runbook_root = ROOT / "docs/runbooks"
    assert runbooks.issubset({path.name for path in runbook_root.glob("*.md")})
    for filename in runbooks:
        content = (runbook_root / filename).read_text()
        assert "Owner" in content
        assert "## Trigger" in content or "## Scheduled restore drill" in content
        assert "evidence" in content.lower()


def test_independent_review_is_never_claimed_by_empty_scaffolding() -> None:
    """Planning and an empty ledger must stay visibly distinct from review."""
    plan = " ".join(_read("docs/INDEPENDENT_REVIEW_PLAN.md").split())
    dispositions = " ".join(_read("docs/REVIEW_DISPOSITIONS.md").split())
    assert "No independent review is claimed" in plan
    assert "pending gate" in dispositions
    assert "Not publishable as reviewed" in dispositions
