#!/usr/bin/env python3
"""Dress-Up Goose: a big, one-piece goose that kids dress for the day's
weather or a special occasion, plus a wardrobe, a grass stand, and cards
(Sunny, Rainy, Snowy, Windy, Cloudy, Birthday, Valentine's, St. Patrick's,
Spring, Halloween, Holidays, Graduation).

The whole set is scaled to the largest goose that fits the P2S bed
(about 25 cm across); clothes, pegs, stand and cards scale with it.

How it works
  * The goose prints FLAT in one piece (no supports) and stands in a
    grass base. Five orange pegs on its front hold the clothes: HAT, NECK,
    BODY, WING (hand) and FEET.
  * Every clothing piece is a flat, chunky, two-color piece with a hole that
    slips over its peg. The goose leans back a little so clothes stay put.
  * Clothes are shaped from the goose's own outline, so they always fit.
  * Kid-safe: no magnets, no small loose parts; every piece is too big to
    fit in a small-parts choke tube (31.7 mm wide, 57 mm deep).

Colors with NO AMS: every print is one color + one filament swap.

Example:
  python models/weather_goose.py
  python models/weather_goose.py --beak-color yellow --no-render
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from manifold3d import Manifold  # noqa: E402
from shapely import affinity  # noqa: E402
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

from printshop import export, geom, printer, render, text  # noqa: E402

# ------------------------------------------------------------------ sizes (mm)
# 2D shapes are drawn in "design units" and multiplied by S (set in main() to
# the largest scale that fits the bed). Thicknesses below are real mm.
S = 1.0
SLAB = 14.0          # goose body thickness (white)
RAISE = 1.6          # beak / legs / feet stick up this much (orange, after the swap)
PILLOW = 2.8         # rounded edge radius on the goose
CLOTH = 4.0          # clothing thickness (base color)
DETAIL = 1.2         # raised details on clothes / cards (second color)
PEG_W, PEG_H = 7.0, 10.0                # design units
PEG_LEN = CLOTH + DETAIL                # peg height above the goose surface (mm)
HAND_PEG_LEN = 2 * CLOTH + DETAIL       # wing peg: coat + umbrella/mittens stack
HOLE_CLEAR = 0.35                       # per side, design units (easy for little hands)
LEAN = 8.0                              # goose leans back so clothes rest on it
BASE_H = 18.0
GOOSE_SLOT_DEPTH = 13.0
CHOKE_MIN = 32.0                        # every piece wider than the choke-test tube

# ------------------------------------------------------------------ goose anatomy
HEAD, HEAD_R = (-48.0, 168.0), 25.0
EYE, EYE_R = (-58.0, 171.0), 5.0
NECK_CTRL = [(-48, 152), (-44, 128), (-34, 108), (-12, 94)]
BODY_C, BODY_RX, BODY_RY, BODY_ROT = (30.0, 70.0), 62.0, 41.0, 6.0
CHEST_C, CHEST_R = (-10.0, 84.0), 30.0
GROUND = -10.0                         # feet stand here (legs got longer)
LEGS = [((2, 36), (0, GROUND + 7)), ((32, 36), (34, GROUND + 7))]
LEG_R = 6.5
PEGS = {
    "hat": (-42.0, 184.0),
    "neck": (-37.0, 120.0),
    "body": (28.0, 54.0),
    "hand": (60.0, 82.0),
    "feet": (0.5, GROUND + 19.0),
}


# ------------------------------------------------------------------ 2D helpers
def sc(g):
    """Design units -> real mm."""
    return affinity.scale(g, S, S, origin=(0, 0))


def fit_scale(G) -> float:
    """Largest scale where the goose (any rotation) still fits the bed."""
    full = unary_union([G["outline"], G["tab"]])
    usable = min(printer.BED[0], printer.BED[1]) - 2 * printer.BED_MARGIN
    best = min(max(b[2] - b[0], b[3] - b[1]) for b in
               (affinity.rotate(full, a, origin=(0, 0)).bounds for a in range(0, 180, 3)))
    return math.floor(usable / best * 200) / 200        # round down to 0.005


def circ(x, y, r):
    return Point(x, y).buffer(r, quad_segs=24)


def ell(x, y, rx, ry, rot=0.0):
    e = affinity.scale(Point(0, 0).buffer(1, quad_segs=32), rx, ry)
    return affinity.translate(affinity.rotate(e, rot, origin=(0, 0)), x, y)


def cap(p, q, r):
    return LineString([p, q]).buffer(r, quad_segs=12)


def soft(g, r):
    """Round convex corners."""
    return g.buffer(-r, quad_segs=12).buffer(r, quad_segs=12)


def rnd(g, r):
    """Round convex and concave corners."""
    return g.buffer(r, quad_segs=12).buffer(-2 * r, quad_segs=12).buffer(r, quad_segs=12)


def smooth(pts, n=4):
    """Chaikin corner-cutting: turns a rough control polygon into a soft shape."""
    p = np.asarray(pts, float)
    for _ in range(n):
        a, b = p, np.roll(p, -1, axis=0)
        p = np.empty((len(a) * 2, 2))
        p[0::2] = 0.75 * a + 0.25 * b
        p[1::2] = 0.25 * a + 0.75 * b
    return Polygon(p)


def foot(lx, toe):
    """Side view of a webbed goose foot, heel at lx, toe pointing left."""
    g = GROUND
    return smooth([(lx + 7, g), (lx - toe, g), (lx - toe - 1, g + 3), (lx - toe + 6, g + 6),
                   (lx - 6, g + 10), (lx + 6, g + 10)], 3)


def bezier(ctrl, n=48):
    p = np.array(ctrl, float)
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t ** 2 * p[2] + t ** 3 * p[3]


def band(pts, r0, r1):
    """Thick curved stroke whose radius goes from r0 to r1 along the path."""
    pts = np.asarray(pts)
    rs = np.linspace(r0, r1, len(pts))
    parts = [unary_union([circ(*pts[i], rs[i]), circ(*pts[i + 1], rs[i + 1])]).convex_hull
             for i in range(len(pts) - 1)]
    return unary_union(parts)


def stadium(c, w=PEG_W, h=PEG_H):
    x, y = c
    return cap((x, y - (h - w) / 2), (x, y + (h - w) / 2), w / 2)


def hole(name, extra=0.0):
    return stadium(PEGS[name], PEG_W + 2 * HOLE_CLEAR + extra, PEG_H + 2 * HOLE_CLEAR + extra)


def ring(g, w):
    return g.buffer(w / 2).difference(g.buffer(-w / 2))


def stripes(angle, spacing, width, extent=400):
    lines = [box(-extent, y - width / 2, extent, y + width / 2) for y in np.arange(-extent, extent, spacing)]
    return affinity.rotate(unary_union(lines), angle, origin=(0, 0))


def snowflake(cx, cy, r, w=2.6):
    parts = [circ(cx, cy, w * 0.9)]
    for k in range(6):
        a = math.radians(90 + 60 * k)
        end = (cx + r * math.cos(a), cy + r * math.sin(a))
        parts.append(cap((cx, cy), end, w / 2))
        bx, by = cx + 0.58 * r * math.cos(a), cy + 0.58 * r * math.sin(a)
        for s in (-1, 1):
            b = a + s * math.radians(45)
            parts.append(cap((bx, by), (bx + 0.32 * r * math.cos(b), by + 0.32 * r * math.sin(b)), w / 2))
    return unary_union(parts)


def flower(cx, cy, r):
    petals = [circ(cx + 0.55 * r * math.cos(math.radians(90 + 72 * k)),
                   cy + 0.55 * r * math.sin(math.radians(90 + 72 * k)), 0.45 * r) for k in range(5)]
    return unary_union(petals).difference(circ(cx, cy, 0.22 * r))


def heart(cx, cy, size):
    h = geom.heart()
    return affinity.translate(affinity.scale(h, size, size, origin=(0, 0)), cx, cy)


def cloud(cx, cy, s=1.0):
    g = unary_union([circ(cx - 10 * s, cy, 8 * s), circ(cx + 1 * s, cy + 6 * s, 11 * s),
                     circ(cx + 12 * s, cy + 0.5 * s, 7.5 * s),
                     soft(box(cx - 18 * s, cy - 8 * s, cx + 19.5 * s, cy + 2 * s), 7.5 * s)])
    return g


def sun(cx, cy, r, rays=8):
    parts = [circ(cx, cy, r)]
    for k in range(rays):
        a = math.radians(360 / rays * k)
        parts.append(cap((cx + (r + 3.2) * math.cos(a), cy + (r + 3.2) * math.sin(a)),
                         (cx + (r + 8.5) * math.cos(a), cy + (r + 8.5) * math.sin(a)), 1.8))
    return unary_union(parts)


def drop(cx, cy, r):
    tip = Polygon([(cx - r * 0.92, cy + r * 0.4), (cx, cy + r * 2.6), (cx + r * 0.92, cy + r * 0.4)])
    return unary_union([circ(cx, cy, r), tip])


def wind_line(y, x0, x1, curl=5.0, w=3.2):
    t = np.linspace(0, 1.5 * math.pi, 24)
    cx, cy = x1, y + curl
    arc = [(cx + curl * math.sin(a), cy - curl * math.cos(a)) for a in t]
    return LineString([(x0, y)] + arc).buffer(w / 2, quad_segs=8)


# ------------------------------------------------------------------ the goose
def goose_shapes():
    neck_pts = bezier(NECK_CTRL)
    head = circ(*HEAD, HEAD_R)
    neck = band(neck_pts, 17, 20)
    body = ell(*BODY_C, BODY_RX, BODY_RY, BODY_ROT)
    chest = circ(*CHEST_C, CHEST_R)
    tail = smooth([(60, 100), (96, 112), (116, 124), (112, 104), (100, 88), (80, 76)], 4)
    torso = rnd(unary_union([body, chest, tail]), 3)
    beak = smooth([(-62, 185), (-86, 182), (-103, 172), (-102, 158), (-88, 152), (-62, 151)], 4)
    legs = unary_union([cap(a, b, LEG_R) for a, b in LEGS])
    feet = unary_union([foot(LEGS[0][1][0], 24), foot(LEGS[1][1][0], 18)])
    tab = box(-18, GROUND - 10, 40, GROUND + 0.6)
    outline = unary_union([head, neck, torso, beak, legs, feet])
    outline = rnd(outline, 1.5)
    outline = unary_union([Polygon(p.exterior) for p in getattr(outline, "geoms", [outline])])
    wing = smooth([(-2, 90), (24, 101), (54, 104), (82, 99), (100, 88), (84, 76),
                   (62, 66), (34, 62), (8, 70)], 4)
    return dict(head=head, neck=neck, body=body, chest=chest, torso=torso, beak=beak,
                legs=legs, feet=feet, tab=tab, outline=outline, wing=wing)


def build_goose(G):
    full = sc(unary_union([G["outline"], G["tab"]]))
    slab = geom.extrude_rounded(full, SLAB, 0, radius=PILLOW)
    # wing + feather grooves, beak smile, eye pocket with a shine
    grooves = unary_union([
        ring(G["wing"], 1.5),
        LineString([(86, 90), (74, 82), (66, 78)]).buffer(0.75),
        LineString([(78, 76), (66, 72), (56, 70)]).buffer(0.75),
    ])
    slab = slab - geom.extrude(sc(grooves), 2.0, SLAB - 1.2)
    eye = sc(circ(*EYE, EYE_R).difference(circ(EYE[0] + 1.8, EYE[1] + 1.8, 1.4)))
    slab = slab - geom.extrude(eye, 3.0, SLAB - 1.6)
    # peg roots (white, below the swap height)
    roots = sc(unary_union([stadium(c) for c in PEGS.values()]))
    slab = slab + geom.extrude(roots, 2.4, SLAB - 2.0)

    # orange: beak, legs, feet + all pegs (everything above SLAB)
    legs_only = G["legs"].difference(G["torso"].buffer(1.0))
    orange2d = sc(unary_union([G["beak"].intersection(G["outline"]), legs_only, G["feet"]]))
    orange2d = orange2d.buffer(-(PILLOW + 0.4), quad_segs=12)
    orange = geom.extrude_chamfered(orange2d, RAISE, SLAB, chamfer=0.4)
    smile = LineString([(-98, 163), (-86, 162), (-70, 165)]).buffer(0.7)
    orange = orange - geom.extrude(sc(smile), 2, SLAB + RAISE - 0.6)
    for name, c in PEGS.items():
        length = HAND_PEG_LEN if name == "hand" else PEG_LEN
        peg = geom.extrude_chamfered(sc(stadium(c)), length, SLAB, chamfer=0.8)
        orange = orange + peg
    eye_fill = geom.extrude(eye, 1.6, SLAB - 1.6)
    return slab, orange, eye_fill


# ------------------------------------------------------------------ clothes
@dataclass
class Piece:
    key: str
    title: str
    slot: str
    tags: list[str]          # outfits it belongs to
    shape: object            # 2D outline (goose design units)
    details: object          # 2D raised details
    color: str
    detail_color: str
    covers_hand: bool = False  # body garments the wing peg pokes through
    meshes: tuple = field(default=None)


def make_clothes(G):
    P = []
    torso_plus = unary_union([G["body"], G["chest"]])
    coat_region = box(-60, 33, 92, 200)
    coat = rnd(torso_plus.buffer(1.0).intersection(coat_region), 3)
    collar = G["neck"].buffer(1.2).intersection(box(-80, 90, 40, 104))
    coat = rnd(coat.union(collar), 2)
    coat_holes = unary_union([hole("body"), hole("hand", extra=1.0)])
    coat = coat.difference(coat_holes)
    inner = coat.buffer(-1.8)
    keep_clear = coat_holes.buffer(1.6)

    # ---- BODY slot
    sleeve = ring(G["wing"].buffer(-0.5), 1.6)
    rain_det = unary_union([circ(-24, 92, 3), circ(-18, 76, 3), circ(-12, 60, 3), sleeve,
                            ring(soft(box(52, 40, 74, 56), 3), 1.5)])
    P.append(Piece("raincoat", "Raincoat", "body", ["rainy"], coat,
                   rain_det.intersection(inner).difference(keep_clear), "yellow", "black", True))

    quilt = unary_union([box(-80, y - 0.9, 120, y + 0.9) for y in (44, 58, 72, 86, 100)])
    puff_det = quilt.intersection(inner)
    P.append(Piece("puffer-coat", "Puffy snow coat", "body", ["snowy"], coat,
                   puff_det.intersection(inner).difference(keep_clear), "blue", "white", True))

    hood_det = unary_union([heart(-14, 76, 18), ring(soft(box(8, 34, 48, 46), 4), 1.5)])
    P.append(Piece("hoodie", "Hoodie", "body", ["windy", "cloudy"], coat,
                   hood_det.intersection(inner).difference(keep_clear), "green", "white", True))

    shorts = torso_plus.buffer(1.0).intersection(box(-60, 24, 96, 66))
    shorts = unary_union([shorts, soft(box(-9, 22, 11, 40), 3), soft(box(23, 22, 43, 40), 3)])
    shorts_solid = rnd(shorts, 2)
    shorts = shorts_solid.difference(hole("body"))
    sh_inner = shorts.buffer(-1.8)
    waist = shorts_solid.buffer(-1.8).intersection(box(-100, 59, 120, 62.5))
    sh_det = unary_union([waist, flower(-8, 46, 12), flower(52, 44, 11), flower(76, 56, 9)])
    P.append(Piece("shorts", "Summer shorts", "body", ["sunny"], shorts,
                   sh_det.intersection(sh_inner).difference(hole("body").buffer(1.6)), "blue", "white"))

    # ---- HAT slot
    hx, hy = HEAD
    band_line = Polygon([(-120, 180), (40, 174), (40, 400), (-120, 400)])  # above this line
    dome = ell(hx + 1, hy + 16, 29, 24).intersection(band_line)
    beanie = unary_union([dome, circ(hx - 2, hy + 41, 8.5)])
    beanie = rnd(beanie, 1.5).difference(hole("hat"))
    rib_zone = dome.difference(affinity.translate(band_line, 0, 8)).buffer(-1.6)
    ribs = unary_union([box(x - 0.9, 150, x + 0.9, 220) for x in np.arange(-78, -10, 5)])
    bean_det = unary_union([ribs.intersection(rib_zone), circ(hx - 2, hy + 41, 8.5).buffer(-1.6)])
    P.append(Piece("beanie", "Warm beanie", "hat", ["snowy"], beanie,
                 bean_det.difference(hole("hat").buffer(1.6)), "red", "white"))

    brim = ell(hx + 2, 183, 40, 5.5, -4)
    crown = smooth([(-65, 181), (-63, 199), (-56, 207), (-36, 207), (-29, 199), (-27, 181)], 3)
    lens = ell(*EYE, 11, 8.5, 0)
    arm = cap((-48, 173), (-26, 178), 2.2)
    sunhat = rnd(unary_union([brim, crown, lens, arm, cap((-26, 178), (-24, 182), 2.2)]), 1.0)
    sunhat = sunhat.difference(hole("hat"))
    sun_det = unary_union([box(-62, 185.5, -30, 189.5).intersection(crown.buffer(-1.6)),
                           lens.buffer(-1.8)])
    P.append(Piece("sun-hat", "Sun hat + sunglasses", "hat", ["sunny"], sunhat,
                   sun_det.difference(hole("hat").buffer(1.6)), "yellow", "black"))

    rcrown = ell(hx + 2, 190, 22, 15).intersection(box(-100, 183, 20, 260))
    rbrim = soft(Polygon([(-80, 186), (-12, 185), (-3, 176), (-12, 173.5), (-78, 180)]), 2)
    rainhat = rnd(unary_union([rcrown, rbrim]), 1.0).difference(hole("hat"))
    rh_det = box(-70, 183.5, -20, 187.5).intersection(rcrown.buffer(-1.6))
    P.append(Piece("rain-hat", "Rain hat", "hat", ["rainy"], rainhat,
                   rh_det.difference(hole("hat").buffer(1.6)), "yellow", "black"))

    # ---- NECK slot: scarf wraps the neck, tail flies in the wind
    nx, ny = PEGS["neck"]
    wrap = affinity.rotate(soft(box(nx - 23, ny - 8.5, nx + 23, ny + 8.5), 5), 30.5, origin=(nx, ny))
    tail = band(bezier([(-54, 112), (-62, 100), (-70, 94), (-84, 84)], 24), 7, 7)
    fringe = unary_union([affinity.rotate(soft(box(-90.5 + 5 * k, 71, -86.5 + 5 * k, 86), 1.6), 35, origin=(-84, 84))
                          for k in range(3)])
    scarf = rnd(unary_union([wrap, tail]), 1.5)
    scarf = unary_union([scarf, fringe.difference(scarf.buffer(-0.01)).buffer(0)])
    scarf = scarf.difference(hole("neck"))
    sc_det = stripes(125, 8, 3.2).intersection(unary_union([wrap, tail]).buffer(-1.6))
    P.append(Piece("scarf", "Striped scarf", "neck", ["snowy", "windy"], scarf,
                   sc_det.difference(hole("neck").buffer(1.6)), "red", "white"))

    # ---- FEET slot
    def boots_shape(cuff=False):
        parts = []
        g = GROUND
        for (lx, _), toe in ((LEGS[0][1], 27.0), (LEGS[1][1], 33.0)):
            shaft = soft(box(lx - 9, g, lx + 9, g + 29), 3.5)
            toe_g = smooth([(lx + 9, g), (lx - toe, g), (lx - toe - 2, g + 6), (lx - toe + 4, g + 12),
                            (lx - 2, g + 14), (lx + 9, g + 14)], 3)
            parts += [shaft, toe_g]
            if cuff:
                parts += [circ(lx + dx, g + 29, 4.4) for dx in (-7.4, -2.5, 2.5, 7.4)]
        return rnd(unary_union(parts), 1.0).difference(hole("feet"))

    rb = boots_shape()
    rb_det = unary_union([box(-60, GROUND + 1.6, 60, GROUND + 4.6),
                          box(-60, GROUND + 22.5, 60, GROUND + 26)]).intersection(rb.buffer(-1.6))
    P.append(Piece("rain-boots", "Rain boots", "feet", ["rainy"], rb,
                   rb_det.difference(hole("feet").buffer(1.6)), "yellow", "black"))
    sb = boots_shape(cuff=True)
    cuff_zone = sb.difference(box(-60, GROUND - 10, 80, GROUND + 23))
    sb_det = unary_union([cuff_zone.buffer(-1.6),
                          box(-60, GROUND + 1.6, 60, GROUND + 4.6).intersection(sb.buffer(-1.6))])
    P.append(Piece("snow-boots", "Snow boots", "feet", ["snowy"], sb,
                   sb_det.difference(hole("feet").buffer(1.6)), "red", "white"))

    # ---- WING (hand) slot
    hx2, hy2 = PEGS["hand"]
    palm = ell(hx2, hy2 - 1, 15, 19, 18)
    thumb = ell(hx2 - 15, hy2 + 5, 6.5, 10, -32)
    mcuff = affinity.rotate(soft(box(hx2 - 13, hy2 - 30, hx2 + 13, hy2 - 18), 3), 18, origin=(hx2, hy2))
    mitten = rnd(unary_union([palm, thumb, mcuff]), 1.5).difference(hole("hand"))
    mit_det = unary_union([snowflake(hx2 + 2, hy2 + 4, 8.5, 2.2).difference(hole("hand").buffer(1.8)),
                           mcuff.buffer(-1.6)])
    P.append(Piece("mittens", "Mittens", "hand", ["snowy"], mitten,
                   mit_det.intersection(mitten.buffer(-1.6)), "green", "white"))

    ucx, ucy, ur = 18.0, 228.0, 58.0
    canopy = circ(ucx, ucy, ur).intersection(box(-200, ucy, 200, 400))
    for k in range(4):
        x = ucx - ur + ur / 4 + k * ur / 2
        canopy = canopy.difference(circ(x, ucy - 4.5, ur / 4 * 1.02))
    canopy = canopy.union(circ(ucx, ucy + ur + 2, 4.5))
    shaft = cap((hx2, hy2), (ucx, ucy + 10), 6.0)
    hook = LineString([(hx2, hy2), (hx2, hy2 - 12), (hx2 - 3, hy2 - 17), (hx2 - 9, hy2 - 17),
                       (hx2 - 12, hy2 - 12)]).buffer(4.0, quad_segs=8)
    grip = circ(hx2, hy2, 10.5)
    umbrella = rnd(unary_union([canopy, shaft, hook, grip]), 1.2).difference(hole("hand"))
    ribs_u = unary_union([cap((ucx, ucy + ur - 2), (ucx - ur + k * ur / 2, ucy - 1), 0.9) for k in range(1, 4)])
    drops = unary_union([drop(x, y, 2.4) for x, y in ((ucx - 32, ucy + 14), (ucx - 12, ucy + 30),
                                                      (ucx + 14, ucy + 30), (ucx + 32, ucy + 14))])
    u_det = unary_union([ribs_u, drops]).intersection(canopy.buffer(-1.8))
    P.append(Piece("umbrella", "Umbrella", "hand", ["rainy"], umbrella, u_det, "blue", "white"))

    from goose_occasions import occasion_pieces
    P += occasion_pieces(G, coat, inner, keep_clear, sleeve)
    return P


# ------------------------------------------------------------------ weather cards
CARD_W, CARD_H, TAB_W, TAB_D = 66.0, 76.0, 40.0, 9.0


def card_icon(kind):
    from goose_occasions import occasion_icon
    if kind not in ("sunny", "rainy", "snowy", "windy", "cloudy"):
        return occasion_icon(kind, 0.0, 47.0)
    cx, cy = 0.0, 47.0
    if kind == "sunny":
        return sun(cx, cy, 11)
    if kind == "rainy":
        return unary_union([cloud(cx, cy + 6, 1.0)] + [drop(x, cy - 12, 2.6) for x in (-10, 0, 10)])
    if kind == "snowy":
        return snowflake(cx, cy, 19, 3.2)
    if kind == "windy":
        return unary_union([wind_line(cy + 10, -22, 10, 5), wind_line(cy, -24, 16, 6),
                            wind_line(cy - 10, -20, 4, 4.5)])
    if kind == "cloudy":
        c = cloud(cx + 4, cy - 4, 1.0)
        s = sun(cx - 10, cy + 8, 8.5, rays=8).difference(c.buffer(2.2))
        return unary_union([c, s])
    raise ValueError(kind)


CARD_WORDS = {"sunny": "Sunny", "rainy": "Rainy", "snowy": "Snowy", "windy": "Windy", "cloudy": "Cloudy",
              "birthday": "Birthday", "valentines": "Valentine's", "st-patricks": "St. Patrick's",
              "spring": "Spring", "halloween": "Halloween", "holidays": "Holidays", "graduation": "Graduation"}


def make_card(kind, font):
    body = soft(box(-CARD_W / 2, 0, CARD_W / 2, CARD_H), 9)
    tab = Polygon([(-TAB_W / 2 + 1, -TAB_D), (TAB_W / 2 - 1, -TAB_D), (TAB_W / 2, -TAB_D + 1),
                   (TAB_W / 2, 0.5), (-TAB_W / 2, 0.5), (-TAB_W / 2, -TAB_D + 1)])
    shape = unary_union([body, tab])
    word = text.text_geom(CARD_WORDS[kind], font)
    capw = text.cap_height(font)
    s = min(11.0 / capw, (CARD_W - 12) / (word.bounds[2] - word.bounds[0]))
    word = affinity.scale(word, s, s, origin=(0, 0))
    x0, y0, x1, y1 = word.bounds
    word = affinity.translate(word, -(x0 + x1) / 2, 9 - 0)
    det = unary_union([card_icon(kind), word]).intersection(body.buffer(-2.0))
    return shape, det


# ------------------------------------------------------------------ base
SLOT_Y, CARD_SLOT_Y, CARD_X = 8.0, -24.0, -60.0


def build_base(font):
    front = unary_union([circ(x, -36, 9) for x in np.arange(-92, 96, 15)])
    plan = sc(rnd(unary_union([soft(box(-102, -36, 100, 40), 10), front]), 2))
    base = geom.extrude_rounded(plan, BASE_H, 0, radius=3.0)

    def slot(cx, y, length, thick, depth):
        b = Manifold.cube((length, thick, 2 * depth), center=True)
        b = b.rotate((-LEAN, 0, 0)).translate((cx, y, BASE_H))
        return b

    goose_slot = slot(11.0 * S, SLOT_Y * S, 58 * S + 0.8, SLAB + 0.5, GOOSE_SLOT_DEPTH)
    card_slot = slot(CARD_X * S, CARD_SLOT_Y * S, TAB_W * S + 0.8, CLOTH + 0.5, TAB_D * S + 1.0)
    base = base - goose_slot - card_slot
    words = text.text_geom("Dress the Goose!", font)
    capw = text.cap_height(font)
    s = 8.0 / capw
    words = affinity.scale(words, s, s, origin=(0, 0))
    x0, y0, x1, y1 = words.bounds
    words = sc(affinity.translate(words, 40 - (x0 + x1) / 2, -31 - y0))
    det = geom.extrude_chamfered(words, DETAIL, BASE_H, chamfer=0.4)
    return base, det


# ------------------------------------------------------------------ assembly helpers
def standing(m: trimesh.Trimesh, x=0.0, y=None, centre=SLAB / 2, ground=None) -> trimesh.Trimesh:
    """Goose coords (flat, front = +Z) -> standing in the base slot."""
    y = SLOT_Y * S if y is None else y
    ground = GROUND * S if ground is None else ground
    m = m.copy()
    m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(90), (1, 0, 0)))
    m.apply_translation((0, centre, -ground))
    m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(-LEAN), (1, 0, 0)))
    m.apply_translation((x, y, BASE_H))
    return m


def mesh2(shape, details, z0=0.0):
    shape, details = sc(shape), sc(details)
    base = geom.heal(geom.manifold_to_mesh(geom.extrude_rounded(shape, CLOTH, z0, radius=1.4)))
    det = geom.manifold_to_mesh(geom.extrude_chamfered(details, DETAIL, z0 + CLOTH, chamfer=0.4)) \
        if not details.is_empty else None
    return base, det


def footprint(g) -> tuple[float, float]:
    """(narrowest width, length) of a flat piece."""
    r = g.minimum_rotated_rectangle
    xs, ys = r.exterior.coords.xy
    e = [math.dist((xs[i], ys[i]), (xs[i + 1], ys[i + 1])) for i in range(4)]
    return min(e), max(e)


def choke_risk(g) -> bool:
    """True if the piece (design units) could fit inside the small-parts test
    tube (31.7 mm wide, 57.1 mm deep) once scaled."""
    w, length = footprint(sc(g))
    return w < CHOKE_MIN and length < 58.0


def pack(items, gap=8.0):
    """Pack flat pieces onto as few P2S plates as possible (tries row and column layouts)."""
    a, b = _pack(items, gap, False), _pack(items, gap, True)
    return b if len(b) < len(a) else a


def _pack(items, gap, transpose):
    """Shelf-pack flat pieces. items: list of (name, [meshes]). Returns plates: [[(name, [meshes])]]."""
    W = printer.BED[0] - 2 * printer.BED_MARGIN
    H = printer.BED[1] - 2 * printer.BED_MARGIN

    def bbox(ms):
        v = np.vstack([m.vertices for m in ms])
        return v[:, :2].min(0), v[:, :2].max(0)

    prepared = []
    for name, ms in items:
        lo, hi = bbox(ms)
        w, h = hi - lo
        if transpose:
            w, h = h, w
        prepared.append((name, ms, w, h))
    prepared.sort(key=lambda t: -max(t[2], t[3]))
    plates = []
    for name, ms, w, h in prepared:
        placed = False
        for plate in plates:
            for sh in plate["shelves"]:
                for rot in (False, True):
                    ww, hh = (h, w) if rot else (w, h)
                    if sh["x"] + ww <= W and hh <= sh["h"]:
                        plate["items"].append((name, ms, rot, sh["x"], sh["y"]))
                        sh["x"] += ww + gap
                        placed = True
                        break
                if placed:
                    break
            if not placed:
                y = sum(s["h"] + gap for s in plate["shelves"])
                for rot in sorted((False, True), key=lambda r: (h, w)[r]):
                    ww, hh = (h, w) if rot else (w, h)
                    if ww <= W and y + hh <= H:
                        plate["shelves"].append({"y": y, "h": hh, "x": ww + gap})
                        plate["items"].append((name, ms, rot, 0.0, y))
                        placed = True
                        break
            if placed:
                break
        if not placed:
            rot = w > W
            ww, hh = (h, w) if rot else (w, h)
            plates.append({"shelves": [{"y": 0.0, "h": hh, "x": ww + gap}],
                           "items": [(name, ms, rot, 0.0, 0.0)]})
    out = []
    for plate in plates:
        placed = []
        for name, ms, rot, x, y in plate["items"]:
            if transpose:
                x, y = y, x
            ms = [m.copy() for m in ms]
            if rot:
                for m in ms:
                    m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, (0, 0, 1)))
            lo, _ = bbox(ms)
            for m in ms:
                m.apply_translation((x - lo[0], y - lo[1], 0))
            placed.append((name, ms))
        out.append(placed)
    return out


def lineup(paths, dst, cols=2, bg=(0xee, 0xf1, 0xf5), pad=50, max_px=2000):
    """Grid of outfit renders, trimmed and bottom-aligned."""
    from PIL import Image, ImageChops
    ims = []
    for path in paths:
        im = Image.open(path).convert("RGB")
        mask = ImageChops.difference(im, Image.new("RGB", im.size, bg)).convert("L").point(lambda v: 255 if v > 12 else 0)
        ims.append(im.crop(mask.getbbox()))
    rows = math.ceil(len(ims) / cols)
    cw, ch = max(i.width for i in ims), max(i.height for i in ims)
    out = Image.new("RGB", (cols * cw + (cols + 1) * pad, rows * ch + (rows + 1) * pad), bg)
    for n, im in enumerate(ims):
        r, c = divmod(n, cols)
        out.paste(im, (pad + c * (cw + pad) + (cw - im.width) // 2, pad + r * (ch + pad) + (ch - im.height)))
    out.thumbnail((max_px, max_px))
    out.save(dst)
    return dst


WEATHER = ["sunny", "rainy", "snowy", "windy", "cloudy"]
OCCASIONS = ["birthday", "valentines", "st-patricks", "spring", "halloween", "holidays", "graduation"]
OUTFITS = {
    "sunny": ["sun-hat", "shorts"],
    "rainy": ["rain-hat", "raincoat", "rain-boots", "umbrella"],
    "snowy": ["beanie", "scarf", "puffer-coat", "snow-boots", "mittens"],
    "windy": ["hoodie", "scarf"],
    "cloudy": ["hoodie"],
    "birthday": ["party-hat", "bow-tie", "balloons"],
    "valentines": ["heart-headband", "heart-sweater", "big-heart"],
    "st-patricks": ["leprechaun-hat", "bow-tie", "shamrock"],
    "spring": ["bunny-ears", "egg-basket"],
    "halloween": ["witch-hat", "cape", "pumpkin-bucket"],
    "holidays": ["santa-hat", "holiday-sweater", "scarf", "present"],
    "graduation": ["grad-cap", "grad-gown", "bow-tie", "diploma"],
}


def lay_flat(shape2d, meshes):
    """Rotate a flat piece (real mm) to the angle with the smallest bounding box
    that still fits the bed (long pieces like the umbrella go diagonal)."""
    usable = min(printer.BED[:2]) - 2 * printer.BED_MARGIN
    best = None
    for deg in range(0, 180, 2):
        x0, y0, x1, y1 = affinity.rotate(shape2d, deg, origin=(0, 0)).bounds
        w, h = x1 - x0, y1 - y0
        key = (max(w, h) > usable, w * h if max(w, h) <= usable else max(w, h))
        if best is None or key < best[0]:
            best = (key, deg)
    ang = math.radians(best[1])
    out = []
    for m in meshes:
        m = m.copy()
        m.apply_transform(trimesh.transformations.rotation_matrix(ang, (0, 0, 1)))
        out.append(m)
    return out


def centered(meshes):
    v = np.vstack([m.vertices for m in meshes])
    lo, hi = v.min(0), v.max(0)
    out = []
    for m in meshes:
        m = m.copy()
        m.apply_translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]))
        out.append(m)
    return out


def main(argv=None):
    global S
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scale", type=float, default=0, help="Override the auto (largest-that-fits) scale")
    p.add_argument("--goose-color", default="white")
    p.add_argument("--beak-color", default="orange")
    p.add_argument("--base-color", default="green")
    p.add_argument("--card-color", default="white")
    p.add_argument("--card-detail-color", default="black")
    p.add_argument("--font", default="fredoka")
    p.add_argument("--out", default=None)
    p.add_argument("--no-render", action="store_true")
    a = p.parse_args(argv)
    out = Path(a.out) if a.out else ROOT / "output" / "weather-goose"
    (out / "pieces").mkdir(parents=True, exist_ok=True)
    (out / "plates").mkdir(parents=True, exist_ok=True)
    (out / "previews").mkdir(parents=True, exist_ok=True)
    C = printer.color_hex
    warnings = []

    G = goose_shapes()
    S = a.scale or fit_scale(G)
    slab, orange, eye_fill = build_goose(G)
    goose_m = geom.manifold_to_mesh(slab)
    orange_m = geom.manifold_to_mesh(orange)
    eye_m = geom.manifold_to_mesh(eye_fill)
    gb = goose_m.bounds
    goose_size = (gb[1] - gb[0])[:2]

    pieces = make_clothes(G)
    for pc in pieces:
        pc.meshes = mesh2(pc.shape, pc.details)
        if choke_risk(pc.shape):
            w, l = footprint(sc(pc.shape))
            warnings.append(f"{pc.title} is only {w:.0f} x {l:.0f} mm: small-parts risk for young kids")
        if not pc.meshes[0].is_watertight or (pc.meshes[1] is not None and not pc.meshes[1].is_watertight):
            warnings.append(f"{pc.title}: mesh not watertight")
    by_key = {pc.key: pc for pc in pieces}
    missing = [k for ks in OUTFITS.values() for k in ks if k not in by_key]
    if missing:
        raise SystemExit(f"outfits reference unknown pieces: {missing}")
    cards = {}
    for kind in OUTFITS:
        shape, det = make_card(kind, a.font)
        cards[kind] = (shape, mesh2(shape, det))
    base_m, base_det = build_base(a.font)
    base_m, base_det = geom.manifold_to_mesh(base_m), geom.manifold_to_mesh(base_det)

    # ---------------- previews: the goose dressed for each outfit
    pngs = []
    if not a.no_render:
        frame = by_key["umbrella"].meshes[0].copy()
        frame.apply_translation((0, 0, SLAB + CLOTH))
        frame = standing(frame)

        def scene(outfit, card):
            items = [(standing(goose_m), C(a.goose_color)), (standing(orange_m), C(a.beak_color)),
                     (standing(eye_m), C("black")), (base_m, C(a.base_color)), (base_det, C("white")),
                     (frame, None)]
            covered = any(by_key[k].covers_hand for k in outfit)
            for k in outfit:
                pc = by_key[k]
                z = SLAB + (RAISE if pc.slot == "feet" else 0) + (CLOTH if pc.slot == "hand" and covered else 0)
                for m, col in zip(pc.meshes, (pc.color, pc.detail_color)):
                    if m is None:
                        continue
                    mm = m.copy()
                    mm.apply_translation((0, 0, z))
                    items.append((standing(mm), C(col)))
            if card:
                cb, cd = cards[card][1]
                items.append((standing(cb, CARD_X * S, CARD_SLOT_Y * S, CLOTH / 2, 0.0), C(a.card_color)))
                items.append((standing(cd, CARD_X * S, CARD_SLOT_Y * S, CLOTH / 2, 0.0), C(a.card_detail_color)))
            return items

        pv = out / "previews"
        for kind, outfit in OUTFITS.items():
            pngs += render.render(scene(outfit, kind), pv / f"dressed-{kind}", views=[("front", -78, 10)],
                                  size=(1100, 1300))
        pngs += render.render(scene([], None), pv / "goose", views=[("front", -78, 10), ("angle", -45, 22)],
                              size=(1100, 1300))
        pngs.append(lineup([pv / f"dressed-{k}-front.png" for k in ("sunny", "rainy", "windy", "snowy")],
                           out / "lineup-weather.png", cols=2))
        pngs.append(lineup([pv / f"dressed-{k}-front.png" for k in OCCASIONS] + [pv / "goose-front.png"],
                           out / "lineup-occasions.png", cols=4))

    # ---------------- goose + stand (STL + 3MF)
    results, plate_info = [], []
    gp = export.Plate("goose", [
        export.Part("goose-body", goose_m, C(a.goose_color), f"{a.goose_color} PLA"),
        export.Part("beak-feet-pegs", orange_m, C(a.beak_color), f"{a.beak_color} PLA"),
        export.Part("eye", eye_m, C("black"), "black PLA (AMS only)", in_combined=False),
    ])
    bp = export.Plate("stand", [
        export.Part("stand", base_m, C(a.base_color), f"{a.base_color} PLA"),
        export.Part("stand-words", base_det, C("white"), "white PLA"),
    ])
    plate_pngs = []
    if not a.no_render:
        plate_pngs += render.render([(pt.mesh, pt.color) for pt in gp.parts], out / "previews" / "plate-goose",
                                    views=[("bed", -90, 55)], size=(1000, 900))
        plate_pngs += render.render([(pt.mesh, pt.color) for pt in bp.parts], out / "previews" / "plate-stand",
                                    views=[("bed", -70, 45)], size=(1000, 600))
    results.append(export.save_plate(gp, out, "Dress-Up Goose"))
    results.append(export.save_plate(bp, out, "Dress-Up Goose"))
    plate_info.append(("goose.stl", a.goose_color, a.beak_color, SLAB, "The goose (one piece)"))
    plate_info.append(("stand.stl", a.base_color, "white", BASE_H, "Grass stand"))

    # ---------------- every piece and card on its own (pick any colors in Bambu Studio)
    flat = {}
    for pc in pieces:
        ms = [m for m in pc.meshes if m is not None]
        ms = centered(lay_flat(sc(pc.shape), ms))
        flat[pc.key] = (pc, ms)
        parts = [export.Part(pc.key, ms[0], C(pc.color), f"{pc.color} PLA")]
        if len(ms) > 1:
            parts.append(export.Part(f"{pc.key}-details", ms[1], C(pc.detail_color), f"{pc.detail_color} PLA"))
        export.write_3mf(parts, out / "pieces" / f"{pc.key}.3mf", pc.title)
    for kind, (shape, ms) in cards.items():
        ms = centered(lay_flat(sc(shape), [m for m in ms if m is not None]))
        flat[f"card-{kind}"] = (None, ms)
        export.write_3mf([export.Part(f"card-{kind}", ms[0], C(a.card_color), f"{a.card_color} PLA"),
                          export.Part(f"card-{kind}-details", ms[1], C(a.card_detail_color),
                                      f"{a.card_detail_color} PLA")],
                         out / "pieces" / f"card-{kind}.3mf", f"{CARD_WORDS[kind]} card")

    # ---------------- ready-made plates: one base color + one swap color each
    groups = {}
    for pc in pieces:
        groups.setdefault(pc.color, []).append(pc)
    plate_jobs = []
    for color, members in groups.items():
        dcolors = [pc.detail_color for pc in members]
        dcolor = max(dict.fromkeys(dcolors), key=dcolors.count)
        plate_jobs.append((f"clothes-{color}", color, dcolor, [(pc.key, flat[pc.key][1]) for pc in members]))
    plate_jobs.append(("cards", a.card_color, a.card_detail_color,
                       [(f"card-{k}", flat[f"card-{k}"][1]) for k in WEATHER + OCCASIONS]))
    for label, color, dcolor, items in plate_jobs:
        for i, placed in enumerate(pack(items)):
            name = label if i == 0 else f"{label}-{i + 1}"
            base_parts = [ms[0] for _, ms in placed]
            det_parts = [ms[1] for _, ms in placed if len(ms) > 1]
            parts = [export.Part("pieces", trimesh.util.concatenate(base_parts), C(color), f"{color} PLA"),
                     export.Part("details", trimesh.util.concatenate(det_parts), C(dcolor), f"{dcolor} PLA")]
            plate = export.Plate(name, parts)
            export.center_on_bed(plate)
            size = export.check_fit(plate)
            export.write_3mf(plate.parts, out / "plates" / f"{name}.3mf", f"Dress-Up Goose - {name}")
            what = ", ".join(n.replace("card-", "") for n, _ in placed)
            plate_info.append((f"plates/{name}.3mf", color, dcolor, CLOTH, what))
            if not a.no_render:
                plate_pngs += render.render([(pt.mesh, pt.color) for pt in plate.parts],
                                            out / "previews" / f"plate-{name}",
                                            views=[("bed", -90, 62)], size=(1000, 900))

    # ---------------- notes
    gw, gh = goose_size
    lines = ["# Dress-Up Goose (weather + special occasions)", "",
             f"The goose is scaled to the biggest size that fits the P2S: **{gw / 10:.1f} cm wide x {gh / 10:.1f} cm tall**",
             f"(scale {S:.3f}). It prints flat in ONE piece, then stands in a grass base with a slot for the",
             "card of the day. Five orange pegs hold the clothes: head, neck, belly, wing, front leg.", "",
             "## What to print", "",
             "Everything: 0.20 mm layers, 2-3 walls, 15% infill, **no supports**.", "",
             "| File | Start with | Swap at | Then | What's on it |", "|---|---|---|---|---|"]
    for name, c1, c2, z, what in plate_info:
        lines.append(f"| `{name}` | {c1} | **{z + printer.LAYER:.2f} mm** | {c2} | {what} |")
    lines += ["",
              "**Pick your own colors:** every piece is also in `pieces/` as its own 3MF (shape + details as",
              "two parts). Drag the ones you want onto a plate in Bambu Studio and choose any filament.",
              "Without an AMS, put same-colored pieces on one plate and add one color change at the swap height",
              f"(clothes and cards all swap at **{CLOTH + printer.LAYER:.2f} mm**).", "",
              "**How to swap without an AMS:** slice, open Preview, drag the layer slider to the swap height,",
              "right-click **+**, choose *Add color change*. The P2S pauses so you can load the next color.",
              "When Bambu Studio asks to load a 3MF 'as a single object with multiple parts', answer **Yes**.", "",
              "**Goose eye:** a pocket with a shine dot. Dot it with a black marker (the AMS 3MF fills it).", "",
              "## Which peg?", "", "| Peg | Pieces |", "|---|---|"]
    slot_names = {"hat": "Top of head", "neck": "Neck", "body": "Belly",
                  "hand": "Wing (goes on top of a coat)", "feet": "Front leg"}
    for slot, label in slot_names.items():
        lines.append(f"| {label} | " + ", ".join(pc.title for pc in pieces if pc.slot == slot) + " |")
    lines += ["", "## Outfits", ""]
    for kind, outfit in OUTFITS.items():
        lines.append(f"- **{CARD_WORDS[kind]}**: " + ", ".join(by_key[k].title for k in outfit))
    lines += ["", "## Assembly", "",
              "Push the goose's bottom tab into the long slot in the stand (beak toward the card slot).",
              "The card slides into the short slot in front. Clothes slip over the orange pegs;",
              "if a hole is snug, twist a pencil in it or sand lightly.", "",
              "## Safety", "",
              "No piece fits in a small-parts choke tube (31.7 mm wide, 57 mm deep), and there are no magnets",
              "or loose small bits. Check for cracks now and then, like any classroom toy."]
    if warnings:
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in warnings]
    (out / "PRINT_NOTES.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"out": str(out), "scale": S, "goose_mm": [round(gw), round(gh)],
                      "pieces": len(pieces), "cards": len(cards),
                      "plates": [(n, c1, c2, w) for n, c1, c2, _, w in plate_info],
                      "not_watertight": [r["not_watertight"] for r in results],
                      "warnings": warnings, "previews": len(pngs) + len(plate_pngs)}, indent=1))


if __name__ == "__main__":
    main()
