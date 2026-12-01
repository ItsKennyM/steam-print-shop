"""2D icon library for STEAM decor (shapely geometry).

Every icon is normalized so its larger side is 1.0 and it is centered on
(0, 0). Scale it to the size you want in mm. Lines are drawn about 7% of
the icon size thick, so icons stay printable down to ~24 mm (1.7 mm lines).

    from printshop import icons
    g = icons.place(icons.ICONS["atom"](), size=40, x=10, y=20, rot=12)
"""
from __future__ import annotations

import math

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from . import geom, text

W = 0.07  # standard line width (fraction of icon size)


# ------------------------------------------------------------------ helpers
def _c(x, y, r):
    return Point(x, y).buffer(r, quad_segs=16)


def _ell(x, y, rx, ry, rot=0.0):
    e = affinity.scale(Point(0, 0).buffer(1, quad_segs=24), rx, ry)
    return affinity.translate(affinity.rotate(e, rot, origin=(0, 0)), x, y)


def _line(pts, w=W):
    return LineString(pts).buffer(w / 2, quad_segs=8)


def _ring(g, w=W):
    return g.buffer(w / 2).difference(g.buffer(-w / 2))


def _soft(g, r):
    return g.buffer(-r, quad_segs=8).buffer(r, quad_segs=8)


def _norm(g):
    x0, y0, x1, y1 = g.bounds
    s = 1.0 / max(x1 - x0, y1 - y0)
    g = affinity.translate(g, -(x0 + x1) / 2, -(y0 + y1) / 2)
    return affinity.scale(g, s, s, origin=(0, 0)).buffer(0)


def place(g, size, x, y, rot=0.0):
    """Scale a normalized icon to `size` mm and move it to (x, y)."""
    g = affinity.scale(g, size, size, origin=(0, 0))
    g = affinity.rotate(g, rot, origin=(0, 0))
    return affinity.translate(g, x, y).buffer(0)


def _glyph(ch, font="fredoka"):
    return _norm(text.text_geom(ch, font))


# ------------------------------------------------------------------ science
def atom():
    orbits = [_ring(_ell(0, 0, 0.5, 0.17, a)) for a in (0, 60, 120)]
    electrons = [_c(0.5 * math.cos(math.radians(a)), 0.5 * math.sin(math.radians(a)), 0.055)
                 for a in (0, 60, 120)]
    return _norm(unary_union(orbits + electrons + [_c(0, 0, 0.11)]))


def flask():
    body = _soft(Polygon([(-0.1, 0.45), (0.1, 0.45), (0.1, 0.12), (0.38, -0.42), (-0.38, -0.42),
                          (-0.1, 0.12)]), 0.05)
    lip = _soft(box(-0.16, 0.42, 0.16, 0.52), 0.02)
    bubbles = unary_union([_c(0.06, -0.12, 0.06), _c(-0.12, -0.27, 0.05), _c(0.14, -0.3, 0.04)])
    return _norm(unary_union([body, lip]).difference(bubbles))


def planet():
    globe = _c(0, 0, 0.3)
    ring_ = _ring(_ell(0, 0, 0.56, 0.15, -18), 0.08)
    front = ring_.intersection(affinity.rotate(box(-1, -1, 1, 0), -18, origin=(0, 0)))
    back = ring_.difference(globe)
    return _norm(unary_union([globe.difference(front.buffer(0.035)), front, back]))


def dna():
    y = np.linspace(-0.5, 0.5, 80)
    x = 0.2 * np.sin(2 * math.pi * y / 0.75)
    s1, s2 = _line(np.c_[x, y]), _line(np.c_[-x, y])
    rungs = [_line([(-xi, yi), (xi, yi)], 0.045) for xi, yi in zip(x[4::7], y[4::7]) if abs(xi) > 0.06]
    return _norm(unary_union([s1, s2] + rungs))


def magnifier():
    return _norm(unary_union([_ring(_c(-0.1, 0.1, 0.27), 0.09),
                              _line([(0.1, -0.1), (0.38, -0.38)], 0.14)]))


def leaf():
    lens = _c(-0.2, 0.0, 0.42).intersection(_c(0.2, 0.0, 0.42))       # pointed leaf, upright
    lens = affinity.scale(lens, 1.25, 1.0, origin=(0, 0))
    lens = affinity.rotate(affinity.scale(lens, 1.0, 1.45, origin=(0, 0)), -35, origin=(0, 0))
    veins = [_line([(-0.22, -0.3), (0.2, 0.3)], 0.045)]
    for t in (0.25, 0.5, 0.72):
        x, y = -0.22 + 0.42 * t, -0.3 + 0.6 * t
        veins += [_line([(x, y), (x - 0.14, y + 0.03)], 0.035), _line([(x, y), (x + 0.03, y - 0.14)], 0.035)]
    stem = _line([(-0.24, -0.33), (-0.36, -0.5)], 0.07)
    return _norm(unary_union([lens.difference(unary_union(veins)), stem]))


# ------------------------------------------------------------------ technology
def chip():
    body = _soft(box(-0.28, -0.28, 0.28, 0.28), 0.04)
    pins = []
    for k in (-0.17, -0.06, 0.06, 0.17):
        pins += [box(k - 0.035, 0.32, k + 0.035, 0.45), box(k - 0.035, -0.45, k + 0.035, -0.32),
                 box(0.32, k - 0.035, 0.45, k + 0.035), box(-0.45, k - 0.035, -0.32, k + 0.035)]
    return _norm(unary_union([body.difference(_c(-0.16, 0.16, 0.05))] + pins))


def circuit():
    traces = [_line([(-0.45, -0.25), (-0.1, -0.25), (0.15, 0.0), (0.42, 0.0)]),
              _line([(-0.45, 0.2), (-0.2, 0.2), (0.0, 0.4), (0.3, 0.4)])]
    ends = ((-0.45, -0.25), (0.42, 0.0), (-0.45, 0.2), (0.3, 0.4))
    pads = [_c(x, y, 0.08) for x, y in ends]
    holes = unary_union([_c(x, y, 0.035) for x, y in ends])
    return _norm(unary_union(traces + pads).difference(holes))


def wifi():
    arcs = [_ring(_c(0, -0.3, r)).intersection(Polygon([(0, -0.3), (-1, 0.7), (1, 0.7)])) for r in (0.25, 0.45, 0.65)]
    return _norm(unary_union(arcs + [_c(0, -0.3, 0.08)]))


def robot():
    head = _soft(box(-0.34, -0.3, 0.34, 0.22), 0.08)
    face = unary_union([_c(-0.14, -0.02, 0.07), _c(0.14, -0.02, 0.07), box(-0.14, -0.2, 0.14, -0.15)])
    antenna = unary_union([_line([(0, 0.22), (0, 0.36)], 0.05), _c(0, 0.4, 0.06)])
    ears = unary_union([box(-0.42, -0.12, -0.34, 0.06), box(0.34, -0.12, 0.42, 0.06)])
    return _norm(unary_union([head.difference(face), antenna, ears]))


def bolt():
    return _norm(_soft(Polygon([(0.08, 0.5), (-0.28, -0.04), (-0.02, -0.04), (-0.12, -0.5),
                                (0.28, 0.08), (0.02, 0.08)]), 0.01))


def binary():
    return _glyph("101")


# ------------------------------------------------------------------ engineering
def gear(teeth=10):
    parts = [_c(0, 0, 0.36)]
    for k in range(teeth):
        a = 360 / teeth * k
        parts.append(affinity.rotate(box(-0.065, 0.3, 0.065, 0.48), a, origin=(0, 0)))
    g = _soft(unary_union(parts), 0.015)
    return _norm(g.difference(_c(0, 0, 0.12)))


def wrench():
    head = _c(0.25, 0.25, 0.17)
    jaw = affinity.rotate(box(-0.06, 0.0, 0.06, 0.3), -45, origin=(0, 0))
    jaw = affinity.translate(jaw, 0.25, 0.25)
    handle = _line([(-0.38, -0.38), (0.2, 0.2)], 0.13)
    return _norm(unary_union([head, handle]).difference(jaw))


def bulb():
    glass = unary_union([_c(0, 0.14, 0.3), Polygon([(-0.2, -0.06), (0.2, -0.06), (0.12, -0.2), (-0.12, -0.2)])])
    fil = _ring(_c(0, 0.14, 0.19), 0.05).intersection(Polygon([(0, 0.14), (-0.6, 0.14), (-0.6, 0.8), (0, 0.8)]))
    base = unary_union([box(-0.12, -0.27, 0.12, -0.23), box(-0.12, -0.34, 0.12, -0.3), box(-0.07, -0.4, 0.07, -0.36)])
    return _norm(unary_union([glass.difference(fil), base]))


def rocket():
    body = Polygon([(0, 0.5), (0.13, 0.32), (0.13, -0.18), (-0.13, -0.18), (-0.13, 0.32)])
    body = _soft(body, 0.03)
    fins = unary_union([Polygon([(0.13, -0.02), (0.28, -0.26), (0.13, -0.18)]),
                        Polygon([(-0.13, -0.02), (-0.28, -0.26), (-0.13, -0.18)])])
    flame = _soft(Polygon([(-0.08, -0.22), (0.08, -0.22), (0, -0.46)]), 0.01)
    return _norm(unary_union([body.difference(_c(0, 0.16, 0.06)), fins, flame]))


def bridge():
    xs = np.linspace(-0.5, 0.5, 5)
    parts = [_line([(-0.5, -0.15), (0.5, -0.15)]), _line([(xs[1], 0.15), (xs[3], 0.15)])]
    pts = [(-0.5, -0.15), (xs[1], 0.15), (0.0, -0.15), (xs[3], 0.15), (0.5, -0.15)]
    parts.append(_line(pts))
    parts.append(_line([(xs[1], 0.15), (xs[1], -0.15)], 0.05))
    parts.append(_line([(xs[3], 0.15), (xs[3], -0.15)], 0.05))
    return _norm(unary_union(parts))


def nut():
    hexa = Polygon([(0.4 * math.cos(math.radians(60 * k + 30)), 0.4 * math.sin(math.radians(60 * k + 30)))
                    for k in range(6)])
    return _norm(_soft(hexa, 0.03).difference(_c(0, 0, 0.17)))


# ------------------------------------------------------------------ art
def palette():
    blob = _soft(unary_union([_ell(0, 0, 0.5, 0.38, 8)]), 0.02)
    holes = unary_union([_c(0.2, -0.12, 0.09),                       # thumb hole
                         _c(-0.25, 0.05, 0.065), _c(-0.1, 0.2, 0.065), _c(0.1, 0.22, 0.065),
                         _c(0.28, 0.12, 0.06)])
    notch = _c(0.42, -0.24, 0.14)
    return _norm(blob.difference(unary_union([holes, notch])))


def brush():
    handle = Polygon([(-0.48, -0.42), (-0.42, -0.48), (0.07, -0.04), (-0.04, 0.07)])
    ferrule = affinity.rotate(box(-0.06, 0.0, 0.06, 0.16), -45, origin=(0, 0))
    ferrule = affinity.translate(ferrule, 0.06, 0.04)
    tip = affinity.translate(affinity.rotate(unary_union([_c(0, 0, 0.09),
                                                          Polygon([(-0.09, 0), (0.09, 0), (0, 0.24)])]),
                                             -45, origin=(0, 0)), 0.2, 0.18)
    return _norm(unary_union([_soft(handle, 0.02), ferrule, tip]))


def music():
    heads = unary_union([_ell(-0.26, -0.3, 0.12, 0.085, 20), _ell(0.24, -0.22, 0.12, 0.085, 20)])
    stems = unary_union([box(-0.16, -0.3, -0.11, 0.32), box(0.34, -0.22, 0.39, 0.4)])
    beam = Polygon([(-0.16, 0.26), (0.39, 0.34), (0.39, 0.46), (-0.16, 0.38)])
    return _norm(unary_union([heads, stems, beam]))


def pencil():
    body = Polygon([(-0.3, 0.12), (0.3, 0.12), (0.3, -0.12), (-0.3, -0.12)])
    tip = Polygon([(0.33, 0.12), (0.55, 0.0), (0.33, -0.12)])
    eraser = _soft(box(-0.5, -0.12, -0.34, 0.12), 0.03)
    g = unary_union([body, tip, eraser])
    return _norm(affinity.rotate(g, 45, origin=(0, 0)))


def star():
    return _norm(geom.star())


# ------------------------------------------------------------------ math
def pi():
    bar = _soft(Polygon([(-0.42, 0.25), (0.42, 0.3), (0.42, 0.42), (-0.4, 0.38)]), 0.03)
    left = _line([(-0.18, 0.3), (-0.2, -0.05), (-0.3, -0.42)], 0.13)
    right = _line([(0.18, 0.3), (0.16, -0.25), (0.22, -0.4), (0.34, -0.38)], 0.13)
    return _norm(unary_union([bar, left, right]))


def sqrt():
    return _norm(_line([(-0.48, -0.02), (-0.36, 0.05), (-0.18, -0.38), (0.02, 0.38), (0.48, 0.38)], 0.11))


def infinity():
    t = np.linspace(0, 2 * math.pi, 120)
    x = np.cos(t) / (1 + np.sin(t) ** 2)
    y = np.sin(t) * np.cos(t) / (1 + np.sin(t) ** 2)
    return _norm(LineString(np.c_[x, y * 1.2]).buffer(0.09, quad_segs=8))


def plus():
    return _norm(unary_union([_line([(-0.4, 0), (0.4, 0)], 0.16), _line([(0, -0.4), (0, 0.4)], 0.16)]))


def times():
    return _norm(affinity.rotate(plus(), 45, origin=(0, 0)))


def divide():
    return _norm(unary_union([_line([(-0.4, 0), (0.4, 0)], 0.14), _c(0, 0.28, 0.09), _c(0, -0.28, 0.09)]))


def equals():
    return _norm(unary_union([_line([(-0.4, 0.15), (0.4, 0.15)], 0.14), _line([(-0.4, -0.15), (0.4, -0.15)], 0.14)]))


def set_square():
    tri = Polygon([(-0.45, -0.4), (0.45, -0.4), (-0.45, 0.45)])
    inner = Polygon([(-0.3, -0.27), (0.12, -0.27), (-0.3, 0.13)])
    return _norm(_soft(tri, 0.02).difference(inner))


def protractor():
    arc = _c(0, -0.25, 0.5).difference(_c(0, -0.25, 0.3)).intersection(box(-1, -0.25, 1, 1))
    ticks = [affinity.rotate(box(-0.02, 0.2, 0.02, 0.38), a, origin=(0, 0)) for a in range(-60, 61, 30)]
    ticks = [affinity.translate(t, 0, -0.25) for t in ticks]
    base = box(-0.5, -0.32, 0.5, -0.25)
    return _norm(unary_union([arc.difference(unary_union(ticks)), base]))


def percent():
    return _glyph("%")


# ------------------------------------------------------------------ challenges / awards
def paper_plane():
    top = Polygon([(-0.5, 0.02), (0.5, 0.3), (-0.12, -0.06)])
    bottom = Polygon([(-0.12, -0.06), (0.5, 0.3), (-0.02, -0.34)])
    plane = unary_union([top, bottom.difference(LineString([(-0.12, -0.06), (0.5, 0.3)]).buffer(0.03))])
    trail = [_line([(-0.5 + 0.17 * k, -0.2 - 0.04 * k), (-0.42 + 0.17 * k, -0.22 - 0.04 * k)], 0.045)
             for k in range(2)]
    return _norm(unary_union([plane] + trail))


def egg_drop():
    egg = _ell(0, -0.25, 0.17, 0.22)
    canopy = _c(0, 0.18, 0.42).intersection(box(-1, 0.18, 1, 1))
    canopy = canopy.difference(unary_union([_c(x, 0.18, 0.105) for x in (-0.315, -0.105, 0.105, 0.315)]))
    lines = [_line([(x, 0.15), (0, -0.04)], 0.035) for x in (-0.36, -0.12, 0.12, 0.36)]
    return _norm(unary_union([canopy, egg] + lines))


def trophy():
    cup = Polygon([(-0.3, 0.45), (0.3, 0.45), (0.2, 0.05), (-0.2, 0.05)])
    cup = unary_union([_soft(cup, 0.04), _c(0, 0.08, 0.2).intersection(box(-1, -1, 1, 0.08))])
    handles = [_ring(_c(-0.3, 0.28, 0.11), 0.06).difference(box(-0.3, -1, 1, 1)),
               _ring(_c(0.3, 0.28, 0.11), 0.06).difference(box(-1, -1, 0.3, 1))]
    stem = box(-0.05, -0.25, 0.05, -0.08)
    base = unary_union([_soft(box(-0.22, -0.38, 0.22, -0.25), 0.02), _soft(box(-0.3, -0.5, 0.3, -0.38), 0.02)])
    star_cut = affinity.translate(affinity.scale(geom.star(), 0.2, 0.2, origin=(0, 0)), 0, 0.26)
    return _norm(unary_union([cup, stem, base] + handles).difference(star_cut))


def code():
    return _glyph("</>", "bungee")


ICONS = {
    "atom": atom, "flask": flask, "planet": planet, "dna": dna, "magnifier": magnifier, "leaf": leaf,
    "chip": chip, "circuit": circuit, "wifi": wifi, "robot": robot, "bolt": bolt, "binary": binary,
    "gear": gear, "wrench": wrench, "bulb": bulb, "rocket": rocket, "bridge": bridge, "nut": nut,
    "palette": palette, "brush": brush, "music": music, "pencil": pencil, "star": star,
    "pi": pi, "sqrt": sqrt, "infinity": infinity, "plus": plus, "times": times, "divide": divide,
    "equals": equals, "set_square": set_square, "protractor": protractor, "percent": percent,
    "paper_plane": paper_plane, "egg_drop": egg_drop, "trophy": trophy, "code": code,
}

SUBJECT_ICONS = {
    "science": ["atom", "flask", "planet", "dna", "magnifier", "leaf"],
    "technology": ["chip", "robot", "circuit", "wifi", "bolt", "binary"],
    "engineering": ["gear", "wrench", "bulb", "rocket", "bridge", "nut"],
    "art": ["palette", "brush", "music", "pencil", "star"],
    "math": ["pi", "sqrt", "infinity", "plus", "divide", "set_square", "protractor", "times", "equals"],
}
