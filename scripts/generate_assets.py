#!/usr/bin/env python3
"""Generate favicon and Open Graph images for METTLE."""

import os
import shutil
import subprocess  # nosec B404
import tempfile
from pathlib import Path

# Try to import PIL, fallback to cairosvg if available
try:
    from PIL import Image

    HAS_PIL = True
except ImportError:
    HAS_PIL = False
    print("Note: PIL not installed. Install with: pip install Pillow")

try:
    import cairosvg

    HAS_CAIRO = True
except ImportError:
    HAS_CAIRO = False


STATIC_DIR = Path(__file__).parent.parent / "static"


def _favicon_svg_bytes() -> bytes:
    """Read the canonical Witnessed Flame favicon SVG from static/."""
    return (STATIC_DIR / "favicon.svg").read_bytes()


def generate_favicon_pngs():
    """Generate PNG favicons from static/favicon.svg using cairosvg."""
    if not HAS_CAIRO:
        print("cairosvg not installed. Install with: pip install cairosvg")
        print("Skipping PNG favicon generation.")
        return

    sizes = {
        "favicon-16.png": 16,
        "favicon-32.png": 32,
        "favicon-48.png": 48,
        "favicon-192.png": 192,
        "favicon-512.png": 512,
        "apple-touch-icon.png": 180,
    }
    svg_bytes = _favicon_svg_bytes()

    for filename, size in sizes.items():
        output_path = STATIC_DIR / filename
        cairosvg.svg2png(
            bytestring=svg_bytes,
            write_to=str(output_path),
            output_width=size,
            output_height=size,
        )
        print(f"Created {filename} ({size}x{size})")


def generate_favicon_ico():
    """Generate multi-resolution ICO from PNGs."""
    if not HAS_PIL:
        print("Pillow not installed. Skipping ICO generation.")
        return

    ico_sizes = [16, 32, 48]
    images = []

    for size in ico_sizes:
        png_path = STATIC_DIR / f"favicon-{size}.png"
        if png_path.exists():
            img = Image.open(png_path)
            images.append(img)

    if images:
        ico_path = STATIC_DIR / "favicon.ico"
        images[0].save(
            ico_path,
            format="ICO",
            sizes=[(img.width, img.height) for img in images],
            append_images=images[1:] if len(images) > 1 else [],
        )
        print("Created favicon.ico")
    else:
        print("No PNG files found for ICO generation. Run generate_favicon_pngs first.")


def _optimize_png(path: Path) -> None:
    """Lossily-imperceptibly optimize a generated PNG with pngquant when available."""
    pngquant = shutil.which("pngquant")
    if not pngquant:
        return
    subprocess.run(  # nosec B603
        [
            pngquant,
            "--quality=85-98",
            "--speed",
            "1",
            "--strip",
            "--force",
            "--output",
            str(path),
            str(path),
        ],
        check=True,
        capture_output=True,
    )


def generate_og_image():
    """Generate the obsidian Witnessed Flame Open Graph image (1200x630)."""
    rsvg = shutil.which("rsvg-convert")
    if not rsvg and not HAS_CAIRO:
        print("Neither rsvg-convert nor cairosvg installed. Skipping OG image.")
        return

    mark_svg = (STATIC_DIR / "mettle-mark.svg").read_text(encoding="utf-8")
    mark_inner = mark_svg[mark_svg.index(">") + 1 : mark_svg.rindex("</svg>")]
    og_svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630">
  <defs>
    <radialGradient id="bgGlow" cx="28%" cy="50%" r="58%">
      <stop offset="0%" stop-color="#14b8a6" stop-opacity="0.16"/>
      <stop offset="55%" stop-color="#0f1222" stop-opacity="0.65"/>
      <stop offset="100%" stop-color="#0a0a12" stop-opacity="1"/>
    </radialGradient>
    <linearGradient id="horizon" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#2dd4bf" stop-opacity="0"/>
      <stop offset="50%" stop-color="#2dd4bf" stop-opacity="0.55"/>
      <stop offset="100%" stop-color="#2dd4bf" stop-opacity="0"/>
    </linearGradient>
    <linearGradient id="panelFill" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#151828"/>
      <stop offset="100%" stop-color="#0f111d"/>
    </linearGradient>
  </defs>
  <rect width="1200" height="630" fill="#0a0a12"/>
  <rect width="1200" height="630" fill="url(#bgGlow)"/>
  <rect x="40" y="40" width="1120" height="550" rx="24" fill="none" stroke="#ffffff" stroke-opacity="0.09" stroke-width="1"/>
  <line x1="220" y1="40" x2="980" y2="40" stroke="url(#horizon)" stroke-width="1.5"/>
  <line x1="220" y1="590" x2="980" y2="590" stroke="url(#horizon)" stroke-width="1.5"/>
  <rect x="94" y="160" width="310" height="310" rx="52" fill="none" stroke="#2dd4bf" stroke-opacity="0.22" stroke-width="1.5"/>
  <rect x="108" y="174" width="282" height="282" rx="44" fill="url(#panelFill)" stroke="#ffffff" stroke-opacity="0.14" stroke-width="1.5"/>
  <line x1="150" y1="175" x2="348" y2="175" stroke="#ffffff" stroke-opacity="0.22" stroke-width="1"/>
  <g transform="translate(154 220) scale(1.9)">{mark_inner}</g>
  <text x="460" y="218" fill="#2dd4bf" font-family="IBM Plex Sans, Inter, sans-serif" font-size="30" font-weight="600" letter-spacing="8">METTLE</text>
  <text x="460" y="302" fill="#f1f5f9" font-family="Space Grotesk, Inter, sans-serif" font-size="68" font-weight="700" letter-spacing="-1.5">Measure your <tspan fill="#2dd4bf">mettle.</tspan></text>
  <text x="460" y="366" fill="#9ca3b8" font-family="Inter, sans-serif" font-size="30" font-weight="400">An experimental reverse CAPTCHA</text>
  <line x1="460" y1="432" x2="1104" y2="432" stroke="#ffffff" stroke-opacity="0.12" stroke-width="1"/>
  <text x="460" y="482" fill="#2dd4bf" font-family="JetBrains Mono, monospace" font-size="24" font-weight="600">mettle.sh</text>
  <text x="1104" y="482" text-anchor="end" fill="#94a3b8" font-family="JetBrains Mono, monospace" font-size="20" font-weight="500">12 SUITES  ·  ED25519 VCP  ·  CREED SPACE</text>
</svg>
"""
    og_path = STATIC_DIR / "og-image.png"
    if rsvg:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".svg", encoding="utf-8", delete=False
        ) as handle:
            handle.write(og_svg)
            tmp_svg = Path(handle.name)
        try:
            subprocess.run(  # nosec B603
                [rsvg, "-w", "1200", "-h", "630", str(tmp_svg), "-o", str(og_path)],
                check=True,
                capture_output=True,
            )
        finally:
            tmp_svg.unlink(missing_ok=True)
    else:
        cairosvg.svg2png(
            bytestring=og_svg.encode("utf-8"),
            write_to=str(og_path),
            output_width=1200,
            output_height=630,
        )
    _optimize_png(og_path)
    print("Created og-image.png (1200x630)")


def main():
    """Generate all assets."""
    print("METTLE Asset Generator")
    print("=" * 40)

    os.makedirs(STATIC_DIR, exist_ok=True)

    print("\n1. Generating favicon PNGs...")
    generate_favicon_pngs()

    print("\n2. Generating favicon.ico...")
    generate_favicon_ico()

    print("\n3. Generating Open Graph image...")
    generate_og_image()

    print("\n" + "=" * 40)
    print("Done! Generated assets in", STATIC_DIR)


if __name__ == "__main__":
    main()
