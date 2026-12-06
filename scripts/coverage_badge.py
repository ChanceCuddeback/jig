"""Draw a coverage badge (SVG) from a Cobertura ``coverage.xml``.

    uv run scripts/coverage_badge.py coverage.xml coverage.svg

The percentage is coverage.py's total, lines and branches together:
(covered lines + covered branches) / (lines + branches), so it matches
``coverage report``.  CI draws it after the full suite on main and pushes
it to the ``badges`` branch, where the README links it.  The repo is
private, so a badge service could not read the report.
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# shields.io's colours, by coverage
COLOURS = [(90, "#4c1"), (80, "#97ca00"), (70, "#a4a61d"), (60, "#dfb317"), (50, "#fe7d37"),
           (0, "#e05d44")]


def total_percent(xml_path: Path) -> float:
    root = ET.parse(xml_path).getroot()
    covered = int(root.get("lines-covered")) + int(root.get("branches-covered", 0))
    valid = int(root.get("lines-valid")) + int(root.get("branches-valid", 0))
    return 100.0 * covered / valid if valid else 0.0


def badge(label: str, value: str, colour: str) -> str:
    """A flat badge in shields.io's style.  Widths come from an average
    character width of Verdana 11 px, close enough for short text."""
    w1, w2 = 6.5 * len(label) + 10, 7.0 * len(value) + 10
    w = w1 + w2
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w:.0f}" height="20" role="img" aria-label="{label}: {value}">
<title>{label}: {value}</title>
<linearGradient id="s" x2="0" y2="100%"><stop offset="0" stop-color="#bbb" stop-opacity=".1"/><stop offset="1" stop-opacity=".1"/></linearGradient>
<clipPath id="r"><rect width="{w:.0f}" height="20" rx="3" fill="#fff"/></clipPath>
<g clip-path="url(#r)"><rect width="{w1:.0f}" height="20" fill="#555"/><rect x="{w1:.0f}" width="{w2:.0f}" height="20" fill="{colour}"/><rect width="{w:.0f}" height="20" fill="url(#s)"/></g>
<g fill="#fff" text-anchor="middle" font-family="Verdana,Geneva,DejaVu Sans,sans-serif" font-size="11">
<text x="{w1 / 2:.1f}" y="15" fill="#010101" fill-opacity=".3">{label}</text><text x="{w1 / 2:.1f}" y="14">{label}</text>
<text x="{w1 + w2 / 2:.1f}" y="15" fill="#010101" fill-opacity=".3">{value}</text><text x="{w1 + w2 / 2:.1f}" y="14">{value}</text>
</g></svg>
"""


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print(__doc__.strip().splitlines()[2].strip(), file=sys.stderr)
        return 2
    pct = total_percent(Path(args[0]))
    colour = next(c for floor, c in COLOURS if pct >= floor)
    Path(args[1]).write_text(badge("coverage", f"{pct:.1f}%", colour), encoding="utf-8")
    print(f"coverage {pct:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
