#!/usr/bin/env python3
"""Validate METTLE's static routes, assets, metadata, and fingerprints."""

from __future__ import annotations

import json
import re
import shutil
import struct

# Media inspection invokes the resolved local ffprobe binary without a shell.
import subprocess  # nosec B404
import sys

# Repository XML is bounded to 64 KiB and rejects DTDs before this parser runs.
import xml.etree.ElementTree as ET  # nosec B405
from functools import cache
from html.parser import HTMLParser
from importlib import import_module
from pathlib import Path
from urllib.parse import urlparse

_fingerprints = import_module(
    f"{__package__}.update_asset_fingerprints"
    if __package__
    else "update_asset_fingerprints"
)
REFERENCE = _fingerprints.REFERENCE
STATIC = _fingerprints.STATIC
asset_version = _fingerprints.asset_version
is_fingerprintable = _fingerprints.is_fingerprintable


ORIGIN = "https://mettle.sh"
PAGES = {
    "index.html": "/",
    "guide.html": "/guide",
    "docs.html": "/guide",
    "test.html": "/test",
    "about.html": "/about",
}
PUBLIC_PAGES = {"index.html", "docs.html", "test.html", "about.html"}
KNOWN_ROUTES = {
    "/",
    "/about",
    "/api",
    "/guide",
    "/indexnow-key.txt",
    "/llms.txt",
    "/sitemap.xml",
    "/robots.txt",
    "/test",
}


class PageParser(HTMLParser):
    """Collect references, identifiers, metadata, and JSON-LD blocks."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.references: list[tuple[str, str]] = []
        self.ids: set[str] = set()
        self.canonical: list[str] = []
        self.og_url: list[str] = []
        self._json_ld = False
        self._json_parts: list[str] = []
        self.json_ld: list[object] = []

    def handle_starttag(
        self, tag: str, attrs_list: list[tuple[str, str | None]]
    ) -> None:
        attrs = dict(attrs_list)
        if identifier := attrs.get("id"):
            self.ids.add(identifier)
        for attribute in ("href", "src", "poster"):
            if value := attrs.get(attribute):
                self.references.append((attribute, value))
        if tag == "link" and attrs.get("rel") == "canonical" and attrs.get("href"):
            self.canonical.append(str(attrs["href"]))
        if tag == "meta" and attrs.get("property") == "og:url" and attrs.get("content"):
            self.og_url.append(str(attrs["content"]))
        if tag == "script" and attrs.get("type") == "application/ld+json":
            self._json_ld = True
            self._json_parts = []

    def handle_data(self, data: str) -> None:
        if self._json_ld:
            self._json_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self._json_ld:
            self._json_ld = False
            self.json_ld.append(json.loads("".join(self._json_parts)))


def _local_path(url: str) -> str | None:
    parsed = urlparse(url)
    if parsed.scheme or parsed.netloc:
        return None
    return parsed.path


def _read_source(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _check_page(name: str, errors: list[str], read_source=_read_source) -> PageParser:
    path = STATIC / name
    parser = PageParser()
    try:
        parser.feed(read_source(path))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"{name}: cannot parse page: {exc}")
        return parser

    route = PAGES[name]
    expected_url = f"{ORIGIN}{route}" if route != "/" else f"{ORIGIN}/"
    if parser.canonical != [expected_url]:
        errors.append(f"{name}: canonical must be exactly {expected_url!r}")
    if parser.og_url != [expected_url]:
        errors.append(f"{name}: og:url must be exactly {expected_url!r}")

    for attribute, value in parser.references:
        parsed = urlparse(value)
        if parsed.scheme in {"http", "https", "mailto"} or value.startswith("//"):
            continue
        local = _local_path(value)
        if not local:
            if parsed.fragment and parsed.fragment not in parser.ids:
                errors.append(f"{name}: missing fragment target #{parsed.fragment}")
            continue
        if local.startswith("/static/"):
            target = STATIC / local.removeprefix("/static/")
            if not target.is_file():
                errors.append(f"{name}: missing {attribute} target {value!r}")
            continue
        if local not in KNOWN_ROUTES:
            errors.append(f"{name}: undocumented route in {attribute}: {value!r}")
    return parser


def _check_fingerprints(errors: list[str], read_source=_read_source) -> None:
    versions: dict[Path, str] = {}
    for source in [*STATIC.rglob("*.css"), *STATIC.glob("*.html")]:
        text = read_source(source)
        for match in REFERENCE.finditer(text):
            relative = match.group("path")
            if not is_fingerprintable(relative):
                continue
            target = STATIC / relative
            if target not in versions:
                if not target.is_file():
                    errors.append(
                        f"{source.relative_to(STATIC)}: missing asset {relative}"
                    )
                    continue
                versions[target] = asset_version(target)
            expected = versions[target]
            if match.group("version") != expected:
                errors.append(
                    f"{source.relative_to(STATIC)}: {relative} needs fingerprint v={expected}"
                )


def _check_manifest(errors: list[str]) -> None:
    try:
        manifest = json.loads((STATIC / "site.webmanifest").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"site.webmanifest: cannot parse: {exc}")
        return
    for icon in manifest.get("icons", []):
        src = str(icon.get("src", ""))
        local = _local_path(src)
        if not local or not local.startswith("/static/"):
            errors.append(f"site.webmanifest: invalid icon path {src!r}")
            continue
        if not (STATIC / local.removeprefix("/static/")).is_file():
            errors.append(f"site.webmanifest: missing icon {src!r}")


def _check_sitemap_and_robots(errors: list[str]) -> None:
    try:
        sitemap = (STATIC / "sitemap.xml").read_bytes()
        if len(sitemap) > 65536:
            raise ValueError("sitemap exceeds the 64 KiB static-site limit")
        if b"<!DOCTYPE" in sitemap or b"<!ENTITY" in sitemap:
            raise ValueError("sitemap DTDs and entities are forbidden")
        # The byte limit and DTD rejection above make entity expansion impossible.
        root = ET.fromstring(sitemap)  # nosec B314
        namespace = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
        locations = {node.text for node in root.findall("s:url/s:loc", namespace)}
    except (OSError, ValueError, ET.ParseError) as exc:
        errors.append(f"sitemap.xml: cannot parse: {exc}")
        return
    expected = {
        f"{ORIGIN}/",
        *{f"{ORIGIN}{PAGES[p]}" for p in PUBLIC_PAGES - {"index.html"}},
    }
    if locations != expected:
        errors.append(
            f"sitemap.xml: locations differ, missing={expected - locations}, extra={locations - expected}"
        )
    robots = (STATIC / "robots.txt").read_text(encoding="utf-8")
    if f"Sitemap: {ORIGIN}/sitemap.xml" not in robots:
        errors.append("robots.txt: canonical sitemap directive is missing")


_VALID_VIDEO_CODECS = {"h264", "av1", "vp9"}
_VALID_AUDIO_CODECS = {"aac", "opus"}
_MAX_AV_DRIFT_SECONDS = 3.5
_MAX_VTT_TAIL_GAP_SECONDS = 15.0
_VTT_CUE_END = re.compile(r"-->\s*(?:(?P<h>\d+):)?(?P<m>\d{2}):(?P<s>\d{2}[.,]\d{3})")

_SMELL_SKIP_DIRS = {"vendor", "node_modules", "_backups", "archive"}
_VOID_TAGS = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}
_SMELL_EYEBROW_CLASSES = {
    "eyebrow",
    "kicker",
    "section-kicker",
    "overline",
    "section-label",
}
_SMELL_PULSE_CLASSES = {"animate-pulse", "animate-ping", "status-dot", "pulse-dot"}
_SMELL_PURPLE_CLASSES = {
    "indigo-500",
    "violet-500",
    "aurora",
    "floatingorbs",
    "morphblob",
}
_SMELL_CSS_EYEBROW = re.compile(
    r"\.(?:eyebrow|kicker|section-kicker|overline|section-label)(?![A-Za-z0-9_-])"
)
_SMELL_CSS_PULSE = re.compile(
    r"\.(?:animate-pulse|animate-ping|status-dot|pulse-dot)(?![A-Za-z0-9_-])"
)
_SMELL_PURPLE = re.compile(
    r"(?:#6366f1|#8b5cf6|#7c3aed|\bindigo-500\b|\bviolet-500\b|"
    r"\bFloatingOrbs\b|\bMorphBlob\b|\.aurora(?![A-Za-z0-9_-]))",
    re.IGNORECASE,
)
_SMELL_TELEMETRY_TEXT = re.compile(
    r"\b(?:SYSTEM\s+ONLINE|LIVE\s+TELEMETRY)\b", re.IGNORECASE
)
_SMELL_UI_EMOJIS = re.compile(
    r"[\U0001F680\u2728\U0001F4A1\U0001F525\U0001F3AF\u26A1\U0001F4CA]"
)
_SMELL_HYPE_COPY = re.compile(
    r"\b(?:Supercharge|Unleash|Revolutionize|Cutting-edge|Next-generation)\b"
    r"|\bIt['\u2019]s\s+not\s+just\s+a\b",
    re.IGNORECASE,
)
_SMELL_STACK_LEAK = re.compile(
    r"\b(?:Built\s+with\s+(?:React|Vite|Hugo)|100%\s+Client-Side\s+WebAssembly)\b",
    re.IGNORECASE,
)


def _mp4_top_level_atoms(path: Path) -> list[str]:
    """Scan top-level ISO BMFF / MP4 atom names without external tools."""
    atoms: list[str] = []
    file_size = path.stat().st_size
    pos = 0
    with path.open("rb") as fh:
        while pos + 8 <= file_size:
            fh.seek(pos)
            header = fh.read(8)
            if len(header) < 8:
                break
            box_size, box_type = struct.unpack(">I4s", header)
            if box_size == 1:
                ext = fh.read(8)
                if len(ext) < 8:
                    break
                box_size = struct.unpack(">Q", ext)[0]
                if box_size < 16:
                    break
            elif box_size == 0:
                box_size = file_size - pos
            elif box_size < 8:
                break
            atoms.append(box_type.decode("latin1"))
            pos += box_size
    return atoms


def _vtt_last_cue_end(vtt_path: Path) -> float | None:
    """Return the latest cue end timestamp in seconds from a WebVTT file."""
    text = vtt_path.read_text(encoding="utf-8")
    end_times = [
        int(m.group("h") or 0) * 3600.0
        + int(m.group("m")) * 60.0
        + float(m.group("s").replace(",", "."))
        for m in _VTT_CUE_END.finditer(text)
    ]
    return max(end_times) if end_times else None


def _probe_mp4(mp4_path: Path, ffprobe_bin: str) -> dict[str, object]:
    """Read stream codecs and durations from an MP4 via ffprobe."""
    result = subprocess.run(  # nosec B603
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,codec_name,duration",
            "-of",
            "json",
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"exit {result.returncode}")
    return json.loads(result.stdout)


def _check_explainer_media(errors: list[str]) -> None:
    """Verify shipped explainer MP4 faststart, A/V streams, and VTT duration parity."""
    ffprobe_bin = shutil.which("ffprobe")
    for mp4_path in sorted(STATIC.rglob("*.mp4")):
        rel = mp4_path.relative_to(STATIC)
        if any(part in _SMELL_SKIP_DIRS for part in rel.parts):
            continue
        if mp4_path.stat().st_size == 0:
            errors.append(f"{rel}: MP4 file is empty")
            continue

        atoms = _mp4_top_level_atoms(mp4_path)
        if "moov" not in atoms or "mdat" not in atoms:
            errors.append(f"{rel}: MP4 missing moov/mdat atoms (found {atoms})")
        elif atoms.index("moov") > atoms.index("mdat"):
            errors.append(
                f"{rel}: MP4 is not faststart-enabled (moov must precede mdat)"
            )

        vtt_path = mp4_path.with_suffix(".vtt")
        vtt_end: float | None = None
        if vtt_path.is_file():
            vtt_end = _vtt_last_cue_end(vtt_path)
            if vtt_end is None or vtt_end <= 0:
                errors.append(f"{vtt_path.relative_to(STATIC)}: VTT has no valid cues")

        if not ffprobe_bin:
            continue

        try:
            probe = _probe_mp4(mp4_path, ffprobe_bin)
        except (OSError, RuntimeError, json.JSONDecodeError) as exc:
            errors.append(f"{rel}: ffprobe failed: {exc}")
            continue

        streams = probe.get("streams", [])
        if not isinstance(streams, list):
            errors.append(f"{rel}: unexpected ffprobe stream payload")
            continue
        video_streams = [
            s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"
        ]
        audio_streams = [
            s for s in streams if isinstance(s, dict) and s.get("codec_type") == "audio"
        ]
        if not any(
            str(s.get("codec_name", "")).lower() in _VALID_VIDEO_CODECS
            for s in video_streams
        ):
            errors.append(f"{rel}: missing valid video stream ({_VALID_VIDEO_CODECS})")
        if not any(
            str(s.get("codec_name", "")).lower() in _VALID_AUDIO_CODECS
            for s in audio_streams
        ):
            errors.append(f"{rel}: missing valid audio stream ({_VALID_AUDIO_CODECS})")

        fmt = probe.get("format", {})
        fmt_dur_raw = fmt.get("duration") if isinstance(fmt, dict) else None
        try:
            fmt_dur = float(fmt_dur_raw) if fmt_dur_raw is not None else 0.0
        except (TypeError, ValueError):
            fmt_dur = 0.0
        if fmt_dur <= 0:
            errors.append(f"{rel}: non-positive media duration")
            continue

        def _stream_duration(stream_list: list[dict[str, object]]) -> float:
            for stream in stream_list:
                raw = stream.get("duration")
                if raw is not None:
                    try:
                        return float(str(raw))
                    except ValueError:
                        continue
            return fmt_dur

        if video_streams and audio_streams:
            v_dur = _stream_duration(video_streams)
            a_dur = _stream_duration(audio_streams)
            if abs(v_dur - a_dur) > _MAX_AV_DRIFT_SECONDS:
                errors.append(
                    f"{rel}: audio/video duration mismatch "
                    f"(video={v_dur:.2f}s, audio={a_dur:.2f}s)"
                )

        if vtt_end is not None and vtt_end > 0:
            if fmt_dur + 0.5 < vtt_end:
                errors.append(
                    f"{rel}: MP4 duration ({fmt_dur:.2f}s) is shorter than "
                    f"companion VTT last cue ({vtt_end:.2f}s)"
                )
            elif fmt_dur - vtt_end > _MAX_VTT_TAIL_GAP_SECONDS:
                errors.append(
                    f"{rel}: MP4 duration ({fmt_dur:.2f}s) diverges from "
                    f"companion VTT last cue ({vtt_end:.2f}s)"
                )


class _UiSmellParser(HTMLParser):
    """Detect high-confidence LLM UI smells in static HTML without prose false positives."""

    def __init__(self, rel: str, errors: list[str]) -> None:
        super().__init__(convert_charrefs=True)
        self._rel = rel
        self._errors = errors
        self._stack: list[tuple[str, bool, list[str]]] = []

    def _in_tags(self, tags: set[str]) -> bool:
        return any(tag in tags for tag, _, _ in self._stack)

    def _in_hero(self) -> bool:
        return any(is_hero for _, is_hero, _ in self._stack)

    def handle_starttag(
        self, tag: str, attrs_list: list[tuple[str, str | None]]
    ) -> None:
        attrs = dict(attrs_list)
        classes = {c.lower() for c in (attrs.get("class") or "").split()}
        elem_id = (attrs.get("id") or "").lower()
        line = self.getpos()[0]

        if hit := sorted(classes & _SMELL_EYEBROW_CLASSES):
            self._errors.append(
                f"{self._rel}:{line}: decorative eyebrow/kicker class {hit}"
            )
        if hit := sorted(classes & _SMELL_PULSE_CLASSES):
            self._errors.append(
                f"{self._rel}:{line}: pulsing status/telemetry class {hit}"
            )
        if hit := sorted(classes & _SMELL_PURPLE_CLASSES):
            self._errors.append(
                f"{self._rel}:{line}: generic purple/aurora utility class {hit}"
            )
        style_attr = attrs.get("style") or ""
        if match := _SMELL_PURPLE.search(style_attr):
            self._errors.append(
                f"{self._rel}:{line}: generic purple/aurora inline style {match.group(0)!r}"
            )

        is_hero = "hero" in elem_id or any("hero" in c for c in classes)
        if tag not in _VOID_TAGS:
            self._stack.append((tag, is_hero, []))

    def handle_data(self, data: str) -> None:
        if not data or self._in_tags({"script", "style", "code", "pre"}):
            return
        line = self.getpos()[0]
        if match := _SMELL_STACK_LEAK.search(data):
            self._errors.append(
                f"{self._rel}:{line}: framework/stack leakage copy {match.group(0)!r}"
            )
        if match := _SMELL_TELEMETRY_TEXT.search(data):
            self._errors.append(
                f"{self._rel}:{line}: fake telemetry badge copy {match.group(0)!r}"
            )
        for _, _, buf in self._stack:
            buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        for idx in range(len(self._stack) - 1, -1, -1):
            if self._stack[idx][0] == tag:
                _, is_hero, buf = self._stack.pop(idx)
                text = " ".join("".join(buf).split())
                if not text:
                    return
                line = self.getpos()[0]
                if tag in {"h1", "h2", "h3", "h4", "button", "nav"}:
                    if match := _SMELL_UI_EMOJIS.search(text):
                        self._errors.append(
                            f"{self._rel}:{line}: decorative UI emoji "
                            f"{match.group(0)!r} inside <{tag}>"
                        )
                if tag in {"h1", "h2", "h3", "h4", "button", "header"} or is_hero:
                    if match := _SMELL_HYPE_COPY.search(text):
                        self._errors.append(
                            f"{self._rel}:{line}: performative hype copy "
                            f"{match.group(0)!r} inside <{tag}>"
                        )
                return


def _check_ui_smells(errors: list[str], read_source=_read_source) -> None:
    """Reject high-confidence LLM UI smells across non-vendored static HTML/CSS."""
    for html_path in sorted(STATIC.rglob("*.html")):
        rel = html_path.relative_to(STATIC)
        if any(part in _SMELL_SKIP_DIRS for part in rel.parts):
            continue
        parser = _UiSmellParser(str(rel), errors)
        parser.feed(read_source(html_path))

    for css_path in sorted(STATIC.rglob("*.css")):
        rel = css_path.relative_to(STATIC)
        if any(part in _SMELL_SKIP_DIRS for part in rel.parts):
            continue
        text = read_source(css_path)
        for label, pattern in (
            ("decorative eyebrow/kicker selector", _SMELL_CSS_EYEBROW),
            ("pulsing status/telemetry selector", _SMELL_CSS_PULSE),
            ("generic purple/aurora monoculture", _SMELL_PURPLE),
        ):
            for match in pattern.finditer(text):
                line = text.count("\n", 0, match.start()) + 1
                errors.append(f"{rel}:{line}: {label} {match.group(0)!r}")


def main() -> int:
    errors: list[str] = []
    read_source = cache(_read_source)
    for name in sorted(PUBLIC_PAGES):
        _check_page(name, errors, read_source)
    _check_fingerprints(errors, read_source)
    _check_manifest(errors)
    _check_sitemap_and_robots(errors)
    _check_explainer_media(errors)
    _check_ui_smells(errors, read_source)
    if errors:
        print("Static site validation failed:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1
    print(
        "Static site validation passed: routes, metadata, assets, fingerprints, "
        "explainer media, and UI smell guards"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
