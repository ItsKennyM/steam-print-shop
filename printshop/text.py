"""Turn a string into 2D shapely geometry using a real font (with kerning).

Uses HarfBuzz for shaping (kerning, accents like á é ñ) and fontTools to
read glyph outlines. Output units: 1.0 = one em, baseline at y=0.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import uharfbuzz as hb
from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTFont
import math
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

FONT_DIR = Path(__file__).resolve().parent.parent / "fonts"

# Short names -> files in fonts/. All are bold, chunky, and print well.
FONTS = {
    "lilita": "LilitaOne.ttf",       # friendly rounded bold (default)
    "luckiest": "LuckiestGuy.ttf",   # cartoon / comic, all caps feel
    "titan": "TitanOne.ttf",         # very heavy, bubbly
    "bungee": "Bungee.ttf",          # blocky signage, ALL CAPS
    "fredoka": "FredokaBold.ttf",    # soft geometric, great for little kids
}


def font_path(font: str) -> Path:
    if font in FONTS:
        return FONT_DIR / FONTS[font]
    p = Path(font)
    if p.exists():
        return p
    raise ValueError(f"Unknown font {font!r}. Use one of {list(FONTS)} or a path to a .ttf/.otf")


class _FlattenPen(BasePen):
    """Collects glyph contours as polylines, flattening Bezier curves."""

    def __init__(self, glyphset, steps: int = 14):
        super().__init__(glyphset)
        self.steps = steps
        self.contours: list[list[tuple[float, float]]] = []
        self._cur: list[tuple[float, float]] | None = None

    def _moveTo(self, p):
        self._cur = [p]

    def _lineTo(self, p):
        self._cur.append(p)

    def _curveToOne(self, p1, p2, p3):
        p0 = self._getCurrentPoint()
        for i in range(1, self.steps + 1):
            t = i / self.steps
            mt = 1 - t
            x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
            y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
            self._cur.append((x, y))

    def _qCurveToOne(self, p1, p2):
        p0 = self._getCurrentPoint()
        for i in range(1, self.steps + 1):
            t = i / self.steps
            mt = 1 - t
            x = mt**2 * p0[0] + 2 * mt * t * p1[0] + t**2 * p2[0]
            y = mt**2 * p0[1] + 2 * mt * t * p1[1] + t**2 * p2[1]
            self._cur.append((x, y))

    def _closePath(self):
        if self._cur and len(self._cur) >= 3:
            self.contours.append(self._cur)
        self._cur = None

    _endPath = _closePath


def _signed_area(pts) -> float:
    a = 0.0
    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
        a += x1 * y2 - x2 * y1
    return a / 2


def _contours_to_geom(contours) -> BaseGeometry:
    """Non-zero-ish fill: biggest contours first; same winding as the largest
    contour adds material, opposite winding cuts a hole."""
    if not contours:
        return Polygon()
    items = [(abs(_signed_area(c)), _signed_area(c) > 0, c) for c in contours]
    items.sort(key=lambda t: -t[0])
    outer_ccw = items[0][1]
    geom: BaseGeometry = Polygon()
    for area, ccw, c in items:
        if area < 1e-6:
            continue
        poly = Polygon(c).buffer(0)
        geom = geom.union(poly) if ccw == outer_ccw else geom.difference(poly)
    return geom


@lru_cache(maxsize=16)
def _load(font: str):
    path = font_path(font)
    tt = TTFont(str(path))
    face = hb.Face(hb.Blob.from_file_path(str(path)))
    return tt, hb.Font(face), tt["head"].unitsPerEm


def text_geom(text: str, font: str = "lilita", tracking: float = 0.0) -> BaseGeometry:
    """Geometry for one line of text. Units: em (font size 1.0), baseline y=0,
    starting at x=0. `tracking` adds extra space between letters (in em)."""
    tt, hbfont, upem = _load(font)
    glyphset = tt.getGlyphSet()
    order = tt.getGlyphOrder()

    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(hbfont, buf, {"kern": True, "liga": False})

    pieces = []
    missing = []
    x = 0.0
    for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
        gname = order[info.codepoint]
        if gname == ".notdef":
            missing.append(text[info.cluster])
        pen = _FlattenPen(glyphset)
        glyphset[gname].draw(pen)
        g = _contours_to_geom(pen.contours)
        if not g.is_empty:
            pieces.append(affinity.translate(g, x + pos.x_offset, pos.y_offset))
        x += pos.x_advance + tracking * upem
    if missing:
        raise ValueError(f"Font {font!r} has no glyph for: {''.join(missing)!r}. Try another font.")
    geom = unary_union(pieces) if pieces else Polygon()
    return affinity.scale(geom, 1 / upem, 1 / upem, origin=(0, 0))


def cap_height(font: str = "lilita") -> float:
    """Height of a capital 'H' in em units (useful for sizing)."""
    b = text_geom("H", font).bounds
    return b[3] - b[1]


def arc_text(s, font, cap_mm, radius, top=True):
    """Text bent around a circle. Top arc reads left-to-right with letters
    pointing outward; bottom arc reads left-to-right with letters pointing in."""
    g = text_geom(s, font)
    k = cap_mm / cap_height(font)
    g = affinity.scale(g, k, k, origin=(0, 0))
    x0, y0, x1, y1 = g.bounds
    g = affinity.translate(g, -(x0 + x1) / 2, -cap_mm / 2)
    g = shapely.segmentize(g, 0.4)

    def bend(xy):
        x, y = xy[:, 0], xy[:, 1]
        if top:
            th, rr = math.pi / 2 - x / radius, radius + y
        else:
            th, rr = -math.pi / 2 + x / radius, radius - y
        return np.c_[rr * np.cos(th), rr * np.sin(th)]
    return shapely.transform(g, bend).buffer(0)
