#!/usr/bin/env python3
"""Make the renderer's font folder from the fonts the site already ships.

    python3 video/remaster-20261207/make_assets.py OUT_DIR

Needs fontTools and brotli. The web fonts are variable, so each weight is cut
out as a static TTF. The renderer draws the METTLE mark from its own copy of
the vector paths; this script stops if they no longer match the site's SVG.
"""

import re
import sys
from pathlib import Path

from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

HERE = Path(__file__).resolve().parent
STATIC = HERE.parents[1] / "static"

# output name: (web font, weight)
FONTS = {
    "SpaceGrotesk-Medium": ("SpaceGrotesk-500", 500),
    "SpaceGrotesk-Bold": ("SpaceGrotesk-700", 700),
    "Inter-Medium": ("Inter-500", 500),
    "Inter-SemiBold": ("Inter-600", 600),
    "JetBrainsMono-Medium": ("JetBrainsMono-500", 500),
}


def check_mark() -> None:
    svg = (STATIC / "mettle-mark.svg").read_text(encoding="utf-8")
    swift = (HERE / "render_trailer.swift").read_text(encoding="utf-8")
    paths = re.findall(r'^let MARK_\w+ = "([^"]+)"', swift, re.M)
    if not paths or any(f'd="{d}"' not in svg for d in paths):
        sys.exit("static/mettle-mark.svg has changed; update MARK_* in the renderer")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    check_mark()
    out = Path(sys.argv[1]) / "fonts"
    out.mkdir(parents=True, exist_ok=True)
    for name, (source, weight) in FONTS.items():
        # Keep the source's timestamp, so the same fonts always give the same bytes.
        font = TTFont(STATIC / "fonts" / f"{source}.woff2", recalcTimestamp=False)
        font.flavor = None
        static = instantiateVariableFont(font, {"wght": weight})
        static["OS/2"].usWeightClass = weight
        static.save(out / f"{name}.ttf")
        print(out / f"{name}.ttf")


if __name__ == "__main__":
    main()
