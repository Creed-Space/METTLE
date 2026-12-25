#!/usr/bin/env python3
"""Generate METTLE's icons from static/favicon.svg.

scripts/render_og_image.cjs renders the picture shown when a page is shared.
"""

import os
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
    rounded = _favicon_svg_bytes()
    # iOS rounds the corners itself and fills transparent ones with black.
    square = rounded.replace(b' rx="20"', b"", 1)

    for filename, size in sizes.items():
        output_path = STATIC_DIR / filename
        cairosvg.svg2png(
            bytestring=square if filename == "apple-touch-icon.png" else rounded,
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


def main():
    """Generate all assets."""
    print("METTLE Asset Generator")
    print("=" * 40)

    os.makedirs(STATIC_DIR, exist_ok=True)

    print("\n1. Generating favicon PNGs...")
    generate_favicon_pngs()

    print("\n2. Generating favicon.ico...")
    generate_favicon_ico()

    print("\n" + "=" * 40)
    print("Done! Generated assets in", STATIC_DIR)


if __name__ == "__main__":
    main()
