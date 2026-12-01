#!/usr/bin/env python3
"""Weather Dress-Up Goose: a big, one-piece goose (about 20 cm tall) that
kids dress for the day's weather, plus a wardrobe, a grass stand, and five
weather cards (Sunny, Rainy, Snowy, Windy, Cloudy).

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
SLAB = 12.0          # goose body thickness (white)
RAISE = 1.6          # beak / legs / feet stick up this much (orange, after the swap)
PILLOW = 2.4         # rounded edge radius on the goose
CLOTH = 3.6          # clothing thickness (base color)
DETAIL = 1.0         # raised details on clothes / cards (second color)
PEG_W, PEG_H = 7.0, 10.0
PEG_LEN = CLOTH + DETAIL                # peg height above the goose surface
HAND_PEG_LEN = 2 * CLOTH + DETAIL       # wing peg: coat + umbrella/mittens stack
HOLE_CLEAR = 0.35                       # per side, easy for little hands
LEAN = 8.0                              # goose leans back so clothes rest on it
BASE_H = 16.0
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
    full = unary_union([G["outline"], G["tab"]])
    slab = geom.extrude_rounded(full, SLAB, 0, radius=PILLOW)
    # wing + feather grooves, beak smile, eye pocket with a shine
    grooves = unary_union([
        ring(G["wing"], 1.5),
        LineString([(86, 90), (74, 82), (66, 78)]).buffer(0.75),
        LineString([(78, 76), (66, 72), (56, 70)]).buffer(0.75),
    ])
    slab = slab - geom.extrude(grooves, 2.0, SLAB - 1.0)
    eye = circ(*EYE, EYE_R).difference(circ(EYE[0] + 1.8, EYE[1] + 1.8, 1.4))
    slab = slab - geom.extrude(eye, 3.0, SLAB - 1.6)
    # peg roots (white, below the swap height)
    roots = unary_union([stadium(c) for c in PEGS.values()])
    slab = slab + geom.extrude(roots, 2.4, SLAB - 2.0)

    # orange: beak, legs, feet + all pegs (everything above SLAB)
    legs_only = G["legs"].difference(G["torso"].buffer(1.0))
    orange2d = unary_union([G["beak"].intersection(G["outline"]), legs_only, G["feet"]])
    orange2d = orange2d.buffer(-(PILLOW + 0.4), quad_segs=12)
    orange = geom.extrude_chamfered(orange2d, RAISE, SLAB, chamfer=0.4)
    smile = LineString([(-98, 163), (-86, 162), (-70, 165)]).buffer(0.7)
    orange = orange - geom.extrude(smile, 2, SLAB + RAISE - 0.6)
    for name, c in PEGS.items():
        length = HAND_PEG_LEN if name == "hand" else PEG_LEN
        peg = geom.extrude_chamfered(stadium(c), length, SLAB, chamfer=0.8)
        orange = orange + peg
    eye_fill = geom.extrude(eye, 1.6, SLAB - 1.6)
    return slab, orange, eye_fill


# ------------------------------------------------------------------ clothes
@dataclass
class Piece:
    key: str
    title: str
    slot: str
    weather: list[str]
    shape: object            # 2D outline (goose coords)
    details: object          # 2D raised details
    color: str
    detail_color: str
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
                   rain_det.intersection(inner).difference(keep_clear), "yellow", "black"))

    quilt = unary_union([box(-80, y - 0.9, 120, y + 0.9) for y in (44, 58, 72, 86, 100)])
    puff_det = quilt.intersection(inner)
    P.append(Piece("puffer-coat", "Puffy snow coat", "body", ["snowy"], coat,
                   puff_det.intersection(inner).difference(keep_clear), "blue", "white"))

    hood_det = unary_union([heart(-14, 76, 18), ring(soft(box(8, 34, 48, 46), 4), 1.5)])
    P.append(Piece("hoodie", "Hoodie", "body", ["windy", "cloudy"], coat,
                   hood_det.intersection(inner).difference(keep_clear), "green", "white"))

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
    return P


# ------------------------------------------------------------------ weather cards
CARD_W, CARD_H, TAB_W, TAB_D = 64.0, 74.0, 40.0, 9.0


def card_icon(kind):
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


def make_card(kind, font):
    body = soft(box(-CARD_W / 2, 0, CARD_W / 2, CARD_H), 9)
    tab = Polygon([(-TAB_W / 2 + 1, -TAB_D), (TAB_W / 2 - 1, -TAB_D), (TAB_W / 2, -TAB_D + 1),
                   (TAB_W / 2, 0.5), (-TAB_W / 2, 0.5), (-TAB_W / 2, -TAB_D + 1)])
    shape = unary_union([body, tab])
    word = text.text_geom(kind.capitalize(), font)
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
    plan = rnd(unary_union([soft(box(-102, -36, 100, 40), 10), front]), 2)
    base = geom.extrude_rounded(plan, BASE_H, 0, radius=3.0)

    def slot(cx, y, length, thick, depth):
        b = Manifold.cube((length, thick, 2 * depth), center=True)
        b = b.rotate((-LEAN, 0, 0)).translate((cx, y, BASE_H))
        return b

    goose_slot = slot(11.0, SLOT_Y, 58 + 0.8, SLAB + 0.5, 11.0)
    card_slot = slot(CARD_X, CARD_SLOT_Y, TAB_W + 0.8, CLOTH + 0.5, TAB_D + 1.0)
    base = base - goose_slot - card_slot
    words = text.text_geom("Dress the Goose!", font)
    capw = text.cap_height(font)
    s = 8.0 / capw
    words = affinity.scale(words, s, s, origin=(0, 0))
    x0, y0, x1, y1 = words.bounds
    words = affinity.translate(words, 40 - (x0 + x1) / 2, -31 - y0)
    det = geom.extrude_chamfered(words, DETAIL, BASE_H, chamfer=0.4)
    return base, det


# ------------------------------------------------------------------ assembly helpers
def standing(m: trimesh.Trimesh, x=0.0, y=SLOT_Y, centre=SLAB / 2, ground=GROUND) -> trimesh.Trimesh:
    """Goose coords (flat, front = +Z) -> standing in the base slot."""
    m = m.copy()
    m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(90), (1, 0, 0)))
    m.apply_translation((0, centre, -ground))
    m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(-LEAN), (1, 0, 0)))
    m.apply_translation((x, y, BASE_H))
    return m


def mesh2(shape, details, z0=0.0):
    base = geom.heal(geom.manifold_to_mesh(geom.extrude_rounded(shape, CLOTH, z0, radius=1.2)))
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
    """True if the piece could fit inside the small-parts test tube
    (31.7 mm wide, 57.1 mm deep)."""
    w, length = footprint(g)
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


def lineup(paths, dst, bg=(0xee, 0xf1, 0xf5), pad=50):
    """2x2 grid of outfit renders, trimmed and bottom-aligned."""
    from PIL import Image, ImageChops
    ims = []
    for path in paths:
        im = Image.open(path).convert("RGB")
        mask = ImageChops.difference(im, Image.new("RGB", im.size, bg)).convert("L").point(lambda v: 255 if v > 12 else 0)
        ims.append(im.crop(mask.getbbox()))
    cw, ch = max(i.width for i in ims), max(i.height for i in ims)
    out = Image.new("RGB", (2 * cw + 3 * pad, 2 * ch + 3 * pad), bg)
    for n, im in enumerate(ims):
        r, c = divmod(n, 2)
        out.paste(im, (pad + c * (cw + pad) + (cw - im.width) // 2, pad + r * (ch + pad) + (ch - im.height)))
    out.thumbnail((1800, 1800))
    out.save(dst)
    return dst


OUTFITS = {
    "sunny": ["sun-hat", "shorts"],
    "rainy": ["rain-hat", "raincoat", "rain-boots", "umbrella"],
    "snowy": ["beanie", "scarf", "puffer-coat", "snow-boots", "mittens"],
    "windy": ["hoodie", "scarf"],
    "cloudy": ["hoodie"],
}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
    out.mkdir(parents=True, exist_ok=True)
    C = printer.color_hex
    warnings = []

    G = goose_shapes()
    slab, orange, eye_fill = build_goose(G)
    goose_m = geom.manifold_to_mesh(slab)
    orange_m = geom.manifold_to_mesh(orange)
    eye_m = geom.manifold_to_mesh(eye_fill)

    pieces = make_clothes(G)
    for pc in pieces:
        pc.meshes = mesh2(pc.shape, pc.details)
        if choke_risk(pc.shape):
            w, l = footprint(pc.shape)
            warnings.append(f"{pc.title} is only {w:.0f} x {l:.0f} mm: small-parts risk for young kids")
    cards = {}
    for kind in OUTFITS:
        shape, det = make_card(kind, a.font)
        cards[kind] = mesh2(shape, det)
    base_m, base_det = build_base(a.font)
    base_m, base_det = geom.manifold_to_mesh(base_m), geom.manifold_to_mesh(base_det)

    by_key = {pc.key: pc for pc in pieces}

    # ---------------- previews: the goose dressed for each kind of weather
    pngs = []
    if not a.no_render:
        def scene(outfit, card):
            items = [(standing(goose_m), C(a.goose_color)), (standing(orange_m), C(a.beak_color)),
                     (standing(eye_m), C("black")), (base_m, C(a.base_color)), (base_det, C("white"))]
            wearing_coat = any(by_key[k].slot == "body" and k != "shorts" for k in outfit)
            for k in outfit:
                pc = by_key[k]
                z = SLAB + (RAISE if pc.slot == "feet" else 0) + (CLOTH if pc.slot == "hand" and wearing_coat else 0)
                b, d = pc.meshes
                bb = b.copy(); bb.apply_translation((0, 0, z))
                items.append((standing(bb), C(pc.color)))
                if d is not None:
                    dd = d.copy(); dd.apply_translation((0, 0, z))
                    items.append((standing(dd), C(pc.detail_color)))
            # same framing for every outfit: include the umbrella invisibly
            frame = by_key["umbrella"].meshes[0].copy()
            frame.apply_translation((0, 0, SLAB + CLOTH))
            items.append((standing(frame), None))
            if card:
                cb, cd = cards[card]
                items.append((standing(cb, CARD_X, CARD_SLOT_Y, CLOTH / 2, 0.0), C(a.card_color)))
                items.append((standing(cd, CARD_X, CARD_SLOT_Y, CLOTH / 2, 0.0), C(a.card_detail_color)))
            return items

        for kind, outfit in OUTFITS.items():
            pngs += render.render(scene(outfit, kind), out / f"dressed-{kind}", views=[("front", -78, 10)],
                                  size=(1100, 1300))
        pngs += render.render(scene([], None), out / "goose", views=[("front", -78, 10), ("angle", -45, 22)],
                              size=(1100, 1300))

    # ---------------- print plates
    results, plate_info = [], []

    goose_flat = [goose_m, orange_m, eye_m]
    gp = export.Plate("goose", [
        export.Part("goose-body", goose_m, C(a.goose_color), f"{a.goose_color} PLA"),
        export.Part("beak-feet-pegs", orange_m, C(a.beak_color), f"{a.beak_color} PLA"),
        export.Part("eye", eye_m, C("black"), "black PLA (AMS only)", in_combined=False),
    ])
    plate_info.append(("goose", a.goose_color, a.beak_color, SLAB, "Goose (one piece)"))
    plate_pngs = []
    if not a.no_render:
        plate_pngs += render.render([(pt.mesh, pt.color) for pt in gp.parts], out / "plate-goose",
                                    views=[("bed", -90, 55)], size=(1000, 900))
    results.append(export.save_plate(gp, out, "Weather Goose"))

    bp = export.Plate("stand", [
        export.Part("stand", base_m, C(a.base_color), f"{a.base_color} PLA"),
        export.Part("stand-words", base_det, C("white"), "white PLA"),
    ])
    plate_info.append(("stand", a.base_color, "white", BASE_H, "Grass stand"))
    if not a.no_render:
        plate_pngs += render.render([(pt.mesh, pt.color) for pt in bp.parts], out / "plate-stand",
                                    views=[("bed", -70, 45)], size=(1000, 600))
    results.append(export.save_plate(bp, out, "Weather Goose"))

    groups = {}
    for pc in pieces:
        groups.setdefault((pc.color, pc.detail_color), []).append(pc)
    groups[(a.card_color, a.card_detail_color, "cards")] = list(OUTFITS)
    for key, members in groups.items():
        color, dcolor = key[0], key[1]
        if len(key) == 3:
            items = [(f"card-{k}", [m for m in cards[k] if m is not None]) for k in members]
            label = "weather-cards"
        else:
            items = [(pc.key, [m for m in pc.meshes if m is not None]) for pc in members]
            label = f"clothes-{color}"
        for i, placed in enumerate(pack(items)):
            name = label if i == 0 else f"{label}-{i + 1}"
            base_parts = [ms[0] for _, ms in placed]
            det_parts = [ms[1] for _, ms in placed if len(ms) > 1]
            plate = export.Plate(name, [
                export.Part("pieces", trimesh.util.concatenate(base_parts), C(color), f"{color} PLA"),
                export.Part("details", trimesh.util.concatenate(det_parts), C(dcolor), f"{dcolor} PLA"),
            ])
            what = ", ".join(n.replace("card-", "") for n, _ in placed)
            plate_info.append((name, color, dcolor, CLOTH, what))
            if not a.no_render:
                plate_pngs += render.render([(pt.mesh, pt.color) for pt in plate.parts], out / f"plate-{name}",
                                            views=[("bed", -90, 62)], size=(1000, 900))
            results.append(export.save_plate(plate, out, "Weather Goose"))

    if not a.no_render:
        pngs.append(lineup([out / f"dressed-{k}-front.png" for k in ("sunny", "rainy", "windy", "snowy")],
                           out / "lineup.png"))

    # ---------------- notes
    lines = ["# Weather Dress-Up Goose", "",
             "A one-piece goose (about 20 cm tall) that kids dress for the weather. Five orange pegs on its",
             "front hold the clothes: hat, neck, body, wing, feet. It stands in a grass base, with a slot in",
             "front for today's weather card.", "",
             "## Prints (every one: 0.20 mm, 2-3 walls, 15% infill, NO supports)", "",
             "| File | Start with | Swap at | Then | What's on it |", "|---|---|---|---|---|"]
    for name, c1, c2, z, what in plate_info:
        lines.append(f"| `{name}.stl` | {c1} | **{z + printer.LAYER:.2f} mm** | {c2} | {what} |")
    lines += ["",
              "To swap without an AMS: slice, open Preview, drag the layer slider to the 'Swap at' height,",
              "right-click **+** and choose *Add color change*. The P2S pauses so you can load the next color.",
              "With an AMS: open the matching `__multicolor.3mf` instead (answer **Yes** to 'single object with",
              "multiple parts') and pick a filament for each part.", "",
              "**Goose eye:** the eye is a little pocket with a shine dot. Dot it with a black marker (or use the",
              "AMS 3MF, which fills it black).", "",
              "## Which peg?", "",
              "| Peg | Pieces |", "|---|---|"]
    slot_names = {"hat": "Top of head", "neck": "Neck", "body": "Belly",
                  "hand": "Wing (goes on top of a coat)", "feet": "Front leg"}
    for slot, label in slot_names.items():
        lines.append(f"| {label} | " + ", ".join(pc.title for pc in pieces if pc.slot == slot) + " |")
    lines += ["", "## Outfits", ""]
    for kind, outfit in OUTFITS.items():
        lines.append(f"- **{kind.capitalize()}**: " + ", ".join(by_key[k].title for k in outfit))
    lines += ["", "## Assembly", "",
              "Push the goose's bottom tab into the long slot in the stand (beak toward the card slot).",
              "The weather card slides into the short slot in front. Clothes slip over the orange pegs;",
              "if a hole is snug, twist a pencil in it or sand lightly.", "",
              "## Safety", "",
              "No piece fits in a small-parts choke tube (31.7 mm wide, 57 mm deep), and there are no magnets",
              "or loose small bits. Pegs are thick (7 x 10 mm). Check for cracks now and then, like any",
              "classroom toy."]
    if warnings:
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in warnings]
    (out / "PRINT_NOTES.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"out": str(out), "plates": [(r["plate"], [round(x) for x in r["size_mm"]],
                                                   r["not_watertight"]) for r in results],
                      "warnings": warnings, "previews": [str(x) for x in pngs + plate_pngs]}, indent=1))


if __name__ == "__main__":
    main()
