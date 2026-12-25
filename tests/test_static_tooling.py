"""Regression tests for static-site maintenance tooling and cache contracts."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import check_static_site, vendor_fontawesome
from scripts.update_footer_year import copyright_label, update_file


ROOT = Path(__file__).resolve().parents[1]


def test_icon_usage_includes_javascript(tmp_path, monkeypatch) -> None:
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text('<i class="fa-brands fa-github"></i>')
    (static / "app.js").write_text(
        "setResultIcon('fa-solid fa-circle-check');"
        "setResultIcon('fa-solid fa-circle-xmark');"
    )
    monkeypatch.setattr(vendor_fontawesome, "ROOT", tmp_path)
    assert vendor_fontawesome._used_icons() == {
        "brands": {"github"},
        "solid": {"circle-check", "circle-xmark"},
    }


@pytest.mark.parametrize(
    ("year", "expected"),
    [
        (2026, "&copy; 2026 Creed Space."),
        (2027, "&copy; 2026-27 Creed Space."),
        (2034, "&copy; 2026-34 Creed Space."),
    ],
)
def test_copyright_label(year: int, expected: str) -> None:
    assert copyright_label(year) == expected


def test_copyright_label_rejects_prelaunch_year() -> None:
    with pytest.raises(ValueError, match="2026 or later"):
        copyright_label(2025)


def test_footer_update_is_scoped_and_idempotent(tmp_path: Path) -> None:
    page = tmp_path / "page.html"
    page.write_text("<footer>&copy; 2026 Creed Space.</footer>", encoding="utf-8")

    assert update_file(page, 2027, check=False) is True
    assert page.read_text(encoding="utf-8") == (
        "<footer>&copy; 2026-27 Creed Space.</footer>"
    )
    assert update_file(page, 2027, check=False) is False
    assert update_file(page, 2028, check=True) is True
    assert "2026-27" in page.read_text(encoding="utf-8")


def test_footer_update_rejects_ambiguous_page(tmp_path: Path) -> None:
    page = tmp_path / "page.html"
    page.write_text("<footer>missing canonical footer</footer>", encoding="utf-8")
    with pytest.raises(ValueError, match="expected one"):
        update_file(page, 2027, check=False)


def test_checked_in_asset_fingerprints_are_current() -> None:
    subprocess.run(
        [sys.executable, "scripts/update_asset_fingerprints.py", "--check"],
        cwd=ROOT,
        check=True,
    )


# Font Awesome 6 spells a glyph as `content`, 7 as the `--fa` custom property.
# Both dialects are kept alive here because the vendoring script only ever sees
# whichever one npm happens to have installed, so a major bump would otherwise
# fail first in CI rather than in this suite.
FONTAWESOME_6_CSS = (
    ".fa-fw{text-align:center;width:1.25em}"
    '.fa-github:before{content:"\\f09b"}'
    '.fa-shield-alt:before,.fa-shield-halved:before{content:"\\f3ed"}'
    '.fa-square-check:before,.fa-check-square:before{content:"\\f14a"}'
)
FONTAWESOME_7_CSS = (
    ".fa-fw{text-align:center;width:1.25em}"
    '.fa-github{--fa:"\\f09b"}'
    '.fa-shield-alt,.fa-shield-halved{--fa:"\\f3ed"}'
    '.fa-square-check,.fa-check-square{--fa:"\\f14a";--fa--fa:"\\f14a\\f14a"}'
)


@pytest.mark.parametrize("css", [FONTAWESOME_6_CSS, FONTAWESOME_7_CSS])
def test_glyph_table_reads_both_fontawesome_dialects(css: str) -> None:
    table = vendor_fontawesome._glyph_table(css)

    assert table["github"] == 0xF09B
    # An alias resolves to the same glyph as the name it is declared beside.
    assert table["shield-alt"] == table["shield-halved"] == 0xF3ED
    assert table["check-square"] == table["square-check"] == 0xF14A
    # A layout-only rule declares no glyph and must not enter the table.
    assert "fw" not in table


@pytest.mark.parametrize("css", [FONTAWESOME_6_CSS, FONTAWESOME_7_CSS])
def test_codepoints_group_icons_by_font_family(css: str) -> None:
    codepoints = vendor_fontawesome._codepoints(
        css, {"brands": {"github"}, "solid": {"shield-halved", "square-check"}}
    )

    assert codepoints == {"brands": {0xF09B}, "solid": {0xF3ED, 0xF14A}}


@pytest.mark.parametrize("css", [FONTAWESOME_6_CSS, FONTAWESOME_7_CSS])
def test_codepoints_reject_an_icon_the_release_no_longer_ships(css: str) -> None:
    """A renamed icon fails the build instead of vendoring a blank glyph."""
    with pytest.raises(RuntimeError, match="fa-retired-icon"):
        vendor_fontawesome._codepoints(
            css, {"brands": {"github"}, "solid": {"retired-icon"}}
        )


def test_static_site_contract() -> None:
    subprocess.run(
        [sys.executable, "scripts/check_static_site.py"],
        cwd=ROOT,
        check=True,
    )


def test_sitemap_checker_rejects_dtds_before_xml_parsing(
    tmp_path: Path, monkeypatch
) -> None:
    """A malicious pull request cannot make CI expand XML entities."""
    (tmp_path / "sitemap.xml").write_text(
        '<!DOCTYPE urlset [<!ENTITY x "expanded">]><urlset>&x;</urlset>',
        encoding="utf-8",
    )
    monkeypatch.setattr(check_static_site, "STATIC", tmp_path)
    errors: list[str] = []

    check_static_site._check_sitemap_and_robots(errors)

    assert errors == [
        "sitemap.xml: cannot parse: sitemap DTDs and entities are forbidden"
    ]


def test_public_guide_and_sitemap_use_canonical_committed_routes(client) -> None:
    guide = client.get("/guide")
    assert guide.status_code == 200
    assert 'rel="canonical" href="https://mettle.sh/guide"' in guide.text
    assert guide.headers["cache-control"] == "public, max-age=0, must-revalidate"

    legacy = client.get("/static/docs.html", follow_redirects=False)
    assert legacy.status_code == 308
    assert legacy.headers["location"] == "/guide"

    sitemap = client.get("/sitemap.xml")
    assert sitemap.status_code == 200
    assert sitemap.content == (ROOT / "static/sitemap.xml").read_bytes()


def test_static_cache_requires_matching_content_fingerprint(client) -> None:
    style = ROOT / "static/style.css"
    version = hashlib.sha256(style.read_bytes()).hexdigest()[:12]

    versioned = client.get(f"/static/style.css?v={version}")
    assert versioned.status_code == 200
    assert versioned.headers["cache-control"] == ("public, max-age=31536000, immutable")

    stale = client.get("/static/style.css?v=000000000000")
    assert stale.status_code == 200
    assert stale.headers["cache-control"] == "public, max-age=0, must-revalidate"


def test_dynamic_api_responses_are_not_cacheable(client) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"


def test_public_llms_description_get_head_and_static_contract(client) -> None:
    expected = (ROOT / "static/llms.txt").read_bytes()
    assert expected.startswith(b"# METTLE\n\n> ")
    assert b"## Overview\n" in expected
    assert b"github.com" not in expected

    response = client.get("/llms.txt")
    assert response.status_code == 200
    assert response.content == expected
    assert response.headers["content-type"] == "text/plain; charset=utf-8"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["cache-control"] == "public, max-age=0, must-revalidate"

    head = client.head("/llms.txt")
    assert head.status_code == 200
    assert head.content == b""
    assert head.headers["content-type"] == response.headers["content-type"]
    assert head.headers["content-length"] == str(len(expected))

    static = client.get("/static/llms.txt")
    assert static.status_code == 200
    assert static.content == expected
    assert static.headers["content-type"] == response.headers["content-type"]
    assert "/llms.txt" not in client.get("/openapi.json").json()["paths"]


def test_site_icon_is_served_at_the_path_clients_guess(client) -> None:
    expected = (ROOT / "static/favicon.ico").read_bytes()
    response = client.get("/favicon.ico")
    assert response.status_code == 200
    assert response.content == expected
    assert response.headers["content-type"].startswith("image/")
    assert response.headers["cache-control"] == "public, max-age=0, must-revalidate"

    head = client.head("/favicon.ico")
    assert head.status_code == 200
    assert head.content == b""
    assert "/favicon.ico" not in client.get("/openapi.json").json()["paths"]


def test_static_gzip_compresses_public_text_only_and_protects_api(client) -> None:
    """Public HTML/CSS/JS compress with Vary while API routes stay uncompressed (BREACH)."""
    page = client.get("/", headers={"Accept-Encoding": "gzip"})
    assert page.status_code == 200
    assert page.headers.get("content-encoding") == "gzip"
    assert "accept-encoding" in page.headers.get("vary", "").lower()

    style = client.get("/static/style.css", headers={"Accept-Encoding": "gzip"})
    assert style.status_code == 200
    assert style.headers.get("content-encoding") == "gzip"

    raw_style = client.get("/static/style.css", headers={"Accept-Encoding": "identity"})
    assert raw_style.status_code == 200
    assert raw_style.headers.get("content-encoding") is None

    api = client.get("/api/health", headers={"Accept-Encoding": "gzip"})
    assert api.status_code == 200
    assert api.headers.get("content-encoding") is None


def test_browser_404_serves_html_while_api_and_json_clients_receive_json(
    client,
) -> None:
    """Browsers get a branded 404 page; API routes and JSON clients always get JSON."""
    html_404 = client.get(
        "/not-a-real-page", headers={"Accept": "text/html,application/xhtml+xml"}
    )
    assert html_404.status_code == 404
    assert "text/html" in html_404.headers["content-type"]
    assert "Route Not Found" in html_404.text

    json_404 = client.get("/not-a-real-page", headers={"Accept": "application/json"})
    assert json_404.status_code == 404
    assert json_404.json()["code"] == "not_found"

    api_404 = client.get(
        "/api/not-a-real-endpoint",
        headers={"Accept": "text/html,application/xhtml+xml"},
    )
    assert api_404.status_code == 404
    assert api_404.json()["code"] == "not_found"


def test_public_pages_honor_if_none_match_weak_and_strong_etags(client) -> None:
    """Public HTML and sitemap routes return 304 Not Modified on matching ETag."""
    for path in ("/", "/guide", "/test", "/about", "/sitemap.xml"):
        first = client.get(path, headers={"Accept-Encoding": "gzip"})
        assert first.status_code == 200
        etag = first.headers.get("etag")
        assert etag

        weak_reval = client.get(
            path, headers={"Accept-Encoding": "gzip", "If-None-Match": etag}
        )
        assert weak_reval.status_code == 304
        assert weak_reval.content == b""

        strong_reval = client.get(
            path,
            headers={
                "Accept-Encoding": "identity",
                "If-None-Match": etag.removeprefix("W/"),
            },
        )
        assert strong_reval.status_code == 304
        assert strong_reval.content == b""

        mismatched = client.get(
            path,
            headers={"Accept-Encoding": "gzip", "If-None-Match": '"stale-etag"'},
        )
        assert mismatched.status_code == 200


def _make_mp4_boxes(atoms: list[bytes]) -> bytes:
    """Build minimal valid top-level MP4 boxes for faststart scanner tests."""
    import struct

    return b"".join(struct.pack(">I4s", 8, atom) for atom in atoms)


def test_legacy_video_builder_refuses_promoted_overwrite_without_flag() -> None:
    """Legacy slide builder must refuse to overwrite promoted site explainer files."""
    from video import build as legacy_build

    with pytest.raises(SystemExit) as excinfo:
        legacy_build.guard_promoted_outputs(ROOT / "static", overwrite_promoted=False)
    message = str(excinfo.value)
    assert "--overwrite-promoted" in message
    assert "remaster" in message

    # Default legacy-export directory and explicit --overwrite-promoted are permitted.
    legacy_build.guard_promoted_outputs(
        ROOT / "video/build/legacy-export", overwrite_promoted=False
    )
    legacy_build.guard_promoted_outputs(ROOT / "static", overwrite_promoted=True)


def test_explainer_media_checker_enforces_faststart_streams_and_vtt_parity(
    tmp_path: Path, monkeypatch
) -> None:
    """Shipped MP4 checks catch moov-after-mdat, missing audio, and VTT drift."""
    monkeypatch.setattr(check_static_site, "STATIC", tmp_path)
    monkeypatch.setattr(check_static_site.shutil, "which", lambda _: "/usr/bin/ffprobe")

    mp4 = tmp_path / "mettle-explainer.mp4"
    vtt = tmp_path / "mettle-explainer.vtt"
    vtt.write_text(
        "WEBVTT\n\n1\n00:01:55.000 --> 00:01:58.340\nMeasure your mettle.\n",
        encoding="utf-8",
    )

    # Non-faststart + missing audio + truncated duration relative to VTT.
    mp4.write_bytes(_make_mp4_boxes([b"ftyp", b"mdat", b"moov"]))
    monkeypatch.setattr(
        check_static_site,
        "_probe_mp4",
        lambda *_args: {
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "duration": "90.0"}
            ],
            "format": {"duration": "90.0"},
        },
    )
    errors: list[str] = []
    check_static_site._check_explainer_media(errors)
    joined = "\n".join(errors)
    assert "not faststart-enabled" in joined
    assert "missing valid audio stream" in joined
    assert "shorter than companion VTT" in joined

    # Faststart + valid H.264/AAC + VTT parity passes cleanly.
    mp4.write_bytes(_make_mp4_boxes([b"ftyp", b"moov", b"mdat"]))
    monkeypatch.setattr(
        check_static_site,
        "_probe_mp4",
        lambda *_args: {
            "streams": [
                {"codec_type": "video", "codec_name": "h264", "duration": "120.0"},
                {"codec_type": "audio", "codec_name": "aac", "duration": "120.0"},
            ],
            "format": {"duration": "120.0"},
        },
    )
    ok_errors: list[str] = []
    check_static_site._check_explainer_media(ok_errors)
    assert ok_errors == []


def test_ui_smells_checker_rejects_regressions_and_skips_vendor(
    tmp_path: Path, monkeypatch
) -> None:
    """UI smell gate catches high-confidence regressions while ignoring vendor/."""
    monkeypatch.setattr(check_static_site, "STATIC", tmp_path)
    (tmp_path / "index.html").write_text(
        (
            "<!doctype html><html lang='en'><body>"
            "<header><span class='eyebrow'>Intro</span>"
            "<h1>Supercharge verification</h1></header>"
            "<nav><a href='/'>\U0001f680 Home</a></nav>"
            "<span class='animate-pulse'>SYSTEM ONLINE</span>"
            "<div style='color:#6366f1'>Accent</div>"
            "<footer>Built with React</footer>"
            "</body></html>"
        ),
        encoding="utf-8",
    )
    (tmp_path / "style.css").write_text(
        ".kicker { color: #8b5cf6; }\n", encoding="utf-8"
    )
    vendor = tmp_path / "vendor"
    vendor.mkdir()
    (vendor / "thirdparty.css").write_text(
        ".kicker { color: #6366f1; }\n", encoding="utf-8"
    )

    errors: list[str] = []
    check_static_site._check_ui_smells(errors)
    joined = "\n".join(errors)
    assert "eyebrow" in joined
    assert "animate-pulse" in joined
    assert "SYSTEM ONLINE" in joined
    assert "#6366f1" in joined
    assert "decorative UI emoji" in joined
    assert "performative hype copy" in joined
    assert "framework/stack leakage" in joined
    assert "style.css" in joined
    assert "thirdparty.css" not in joined
