"""Special-occasion wardrobe for the Dress-Up Goose (models/weather_goose.py).

Birthday, Valentine's Day, St. Patrick's Day, Spring, Halloween, Holidays,
Graduation. Every piece hangs on one of the goose's five pegs and is drawn
in the goose's design units (the main script scales everything to fit the
bed). Keep pieces big and chunky: preschool hands, no small parts.
"""
from __future__ import annotations

import math

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

import weather_goose as wg
from printshop import geom

circ, ell, cap, soft, rnd, smooth = wg.circ, wg.ell, wg.cap, wg.soft, wg.rnd, wg.smooth
ring, stripes, heart, hole = wg.ring, wg.stripes, wg.heart, wg.hole
HX, HY = wg.HEAD
NX, NY = wg.PEGS["neck"]
AX, AY = wg.PEGS["hand"]          # wing ("hand") peg
NECK_ANGLE = 30.5                 # across the neck at the neck peg


def hat_line(x):
    """Hats sit above this slanted line (just over the eye)."""
    return 180 - (x + 120) * 6 / 160


ABOVE_LINE = Polygon([(-120, 180), (40, 174), (40, 400), (-120, 400)])


def star(cx, cy, size):
    g = affinity.scale(geom.star(), size, size, origin=(0, 0))
    return affinity.translate(g, cx, cy)


def moon(cx, cy, r):
    return circ(cx, cy, r).difference(circ(cx + r * 0.45, cy + r * 0.25, r * 0.85))


def headband():
    """Wide hairband over the top of the head (covers the hat peg)."""
    return circ(HX, HY, 29).difference(circ(HX, HY, 11)).intersection(ABOVE_LINE)


def hat_band(x0, x1, below=1.5, above=8.0):
    return soft(Polygon([(x0, hat_line(x0) - below), (x1, hat_line(x1) - below),
                         (x1, hat_line(x1) + above), (x0, hat_line(x0) + above)]), 3.5)


def keep_inside(shapes, region, clear):
    """Only the detail shapes that sit fully inside region and away from holes."""
    return unary_union([g for g in shapes if g.within(region) and not g.intersects(clear)])


def shamrock(cx, cy, leaf, stem=True):
    leaves = [affinity.translate(affinity.rotate(heart(0, leaf / 2, leaf), a, origin=(0, 0)), cx, cy)
              for a in (0, 120, 240)]
    parts = leaves + [circ(cx, cy, leaf * 0.22)]
    if stem:
        parts.append(LineString([(cx, cy), (cx + leaf * 0.15, cy - leaf * 0.7),
                                 (cx + leaf * 0.45, cy - leaf * 1.05)]).buffer(leaf * 0.11))
    return unary_union(parts)


def pumpkin(cx, cy, s=1.0):
    body = unary_union([ell(cx, cy, 15 * s, 16 * s), ell(cx - 13 * s, cy, 12 * s, 14.5 * s),
                        ell(cx + 13 * s, cy, 12 * s, 14.5 * s)])
    stem = soft(box(cx - 3 * s, cy + 13 * s, cx + 3 * s, cy + 22 * s), 1.5 * s)
    return unary_union([body, stem])


def pumpkin_face(cx, cy, s=1.0):
    def tri(x, y):
        return soft(Polygon([(x - 4 * s, y - 2.5 * s), (x + 4 * s, y - 2.5 * s), (x, y + 4 * s)]), 0.8 * s)
    smile = ring(ell(cx, cy + 1 * s, 10 * s, 7 * s), 3.2 * s).intersection(box(cx - 20 * s, cy - 20 * s,
                                                                                cx + 20 * s, cy - 1 * s))
    return unary_union([tri(cx - 6.5 * s, cy + 5 * s), tri(cx + 6.5 * s, cy + 5 * s), soft(smile, 1.0 * s)])


def gift(cx, cy, w, h):
    boxg = soft(box(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2 - 5), 2.5)
    lid = soft(box(cx - w / 2 - 3, cy + h / 2 - 7, cx + w / 2 + 3, cy + h / 2 + 2), 2)
    bow = unary_union([ell(cx - 8, cy + h / 2 + 7, 9, 5.5, 25), ell(cx + 8, cy + h / 2 + 7, 9, 5.5, -25),
                       circ(cx, cy + h / 2 + 4, 3.5)])
    return boxg, lid, bow


def grad_cap_icon(cx, cy, s=1.0):
    board = Polygon([(cx - 22 * s, cy + 6 * s), (cx, cy + 14 * s), (cx + 22 * s, cy + 6 * s), (cx, cy - 2 * s)])
    skull = soft(box(cx - 12 * s, cy - 12 * s, cx + 12 * s, cy + 2 * s), 3 * s).difference(board.buffer(1.6 * s))
    cord = LineString([(cx, cy + 6 * s), (cx + 16 * s, cy + 6 * s), (cx + 17 * s, cy - 8 * s)]).buffer(1.2 * s)
    tassel = soft(box(cx + 14.5 * s, cy - 16 * s, cx + 19.5 * s, cy - 7 * s), 1.5 * s)
    return unary_union([board.difference(cord.buffer(1.4 * s)), skull, cord, tassel])


# ------------------------------------------------------------------ pieces
def occasion_pieces(G, coat, inner, keep_clear, sleeve):
    Piece = wg.Piece
    P = []
    hat_hole = hole("hat")
    hat_clear = hat_hole.buffer(1.6)
    hand_hole = hole("hand")
    hand_clear = hand_hole.buffer(1.8)
    neck_hole = hole("neck")
    grip = circ(AX, AY, 10.5)

    # ================= HATS =================
    # Birthday party hat
    cone = soft(Polygon([(-68, hat_line(-68) + 1), (-18, hat_line(-18) + 1), (-38, 236)]), 2.5)
    pband = hat_band(-71, -15, 1.5, 7)
    pom = circ(-38, 238, 8)
    party = rnd(unary_union([cone, pband, pom]), 1.2).difference(hat_hole)
    pdet = unary_union([stripes(-50, 10, 3.6).intersection(cone.buffer(-2.0)).difference(pband.buffer(0.8)),
                        pom.buffer(-1.8)])
    P.append(Piece("party-hat", "Party hat", "hat", ["birthday"], party, pdet.difference(hat_clear),
                   "purple", "yellow"))

    # Valentine's heart headband ("heart boppers")
    hb = headband()
    stems = unary_union([cap((-58, 194), (-68, 212), 2.8), cap((-36, 195), (-26, 213), 2.8)])
    hearts = [heart(-70, 222, 22), heart(-24, 223, 22)]
    hh = rnd(unary_union([hb, stems] + hearts), 1.2).difference(hat_hole)
    hdet = unary_union([h.buffer(-2.4) for h in hearts] + [circ(HX + 22 * math.cos(math.radians(a)),
                                                                HY + 22 * math.sin(math.radians(a)), 2.4)
                                                           for a in (40, 70, 110, 140)])
    P.append(Piece("heart-headband", "Heart headband", "hat", ["valentines"], hh,
                   hdet.intersection(hh.buffer(-1.4)).difference(hat_clear), "pink", "red"))

    # St. Patrick's leprechaun hat (green top hat with buckle)
    crown = soft(Polygon([(-63, hat_line(-63) + 1), (-25, hat_line(-25) + 1), (-21, 218), (-67, 219)]), 3)
    lbrim = ell(-44, 181.5, 37, 5.5, -3)
    lep = rnd(unary_union([crown, lbrim]), 1.2).difference(hat_hole)
    buckle_o, buckle_i = box(-51, 191.5, -37, 203.5), box(-47.5, 195, -40.5, 200)
    lband = crown.intersection(box(-100, 193, 20, 202))
    ldet = unary_union([lband.difference(buckle_o), buckle_o.difference(buckle_i)]).intersection(crown.buffer(-1.8))
    ldet = unary_union([ldet, shamrock(-53, 211, 7.5, stem=False).intersection(crown.buffer(-1.8))])
    P.append(Piece("leprechaun-hat", "Leprechaun hat", "hat", ["st-patricks"], lep,
                   ldet.difference(hat_clear), "green", "black"))

    # Spring bunny ears
    ears = [ell(-58, 222, 8.5, 27, 12), ell(-34, 224, 8.5, 27, -10)]
    bun = rnd(unary_union([headband()] + ears), 1.5).difference(hat_hole)
    inner_ears = unary_union([ell(-58, 224, 4.2, 18, 12), ell(-34, 226, 4.2, 18, -10)])
    P.append(Piece("bunny-ears", "Bunny ears", "hat", ["spring"], bun, inner_ears.difference(hat_clear),
                   "white", "pink"))

    # Halloween witch hat (friendly: orange band + star)
    wcone = smooth([(-64, 183), (-54, 206), (-44, 222), (-30, 234), (-8, 241), (-24, 225), (-30, 212),
                    (-26, 196), (-24, 183)], 3)
    wbrim = ell(-44, 182, 43, 6, -3)
    witch = rnd(unary_union([wcone, wbrim]), 1.2).difference(hat_hole)
    wdet = unary_union([wcone.intersection(box(-100, 187, 20, 194)), star(-43, 206, 10)])
    P.append(Piece("witch-hat", "Witch hat", "hat", ["halloween"], witch,
                   wdet.intersection(wcone.buffer(-1.8)).difference(hat_clear), "black", "orange"))

    # Holidays Santa hat (droops to the back)
    strim = hat_band(-72, -14, 1.5, 9)
    scap = smooth([(-68, 185), (-58, 204), (-38, 214), (-14, 213), (2, 203), (10, 192), (0, 194), (-16, 186)], 3)
    spom = circ(10, 189, 8)
    santa = rnd(unary_union([strim, scap, spom]), 1.2).difference(hat_hole)
    sdet = unary_union([strim.buffer(-1.6), spom.buffer(-1.6)])
    P.append(Piece("santa-hat", "Santa hat", "hat", ["holidays"], santa, sdet.difference(hat_clear),
                   "red", "white"))

    # Graduation cap (mortarboard + tassel hanging behind the head)
    skull = soft(Polygon([(-68, hat_line(-68) - 0.5), (-20, hat_line(-20) - 0.5), (-22, 199), (-66, 199)]), 4)
    board = Polygon([(-94, 202), (-44, 212), (6, 202), (-44, 193)])
    cord = LineString([(-44, 203), (-2, 203), (2, 177)]).buffer(2.7)
    tassel = soft(box(-3, 158, 8, 179), 3)
    grad = rnd(unary_union([skull, board, cord, tassel]), 1.0).difference(hat_hole)
    gdet = unary_union([cord.buffer(-0.9), tassel.buffer(-1.6), circ(-44, 203, 3.4)])
    P.append(Piece("grad-cap", "Graduation cap", "hat", ["graduation"], grad, gdet.difference(hat_clear),
                   "black", "yellow"))

    # ================= NECK =================
    wing = Polygon([(0, 0), (-33, -16), (-37, 0), (-33, 16)])
    knot = soft(box(-7, -9, 7, 9), 3.5)
    bt = soft(unary_union([soft(wing, 3), soft(affinity.scale(wing, -1, 1, origin=(0, 0)), 3), knot]), 1)
    bt = affinity.translate(affinity.rotate(bt, NECK_ANGLE, origin=(0, 0)), NX, NY)
    knot_r = affinity.translate(affinity.rotate(knot, NECK_ANGLE, origin=(0, 0)), NX, NY)
    bow = bt.difference(neck_hole)
    dots = [circ(NX + dx, NY + dy, 2.6) for dx in np.arange(-44, 45, 8.5) for dy in np.arange(-24, 25, 8.5)]
    bdet = keep_inside(dots, bow.buffer(-1.8), unary_union([knot_r.buffer(1.0), neck_hole.buffer(1.6)]))
    P.append(Piece("bow-tie", "Bow tie", "neck", ["birthday", "st-patricks", "graduation"], bow, bdet,
                   "red", "white"))

    # ================= BODY (all have the wing peg poking through) =================
    hearts_pat = [heart(x + (11 if j % 2 else 0), y, 12) for j, y in enumerate(range(40, 116, 17))
                  for x in range(-44, 104, 22)]
    hem = inner.intersection(box(-100, 33, 120, 38.5))
    hs_det = unary_union([keep_inside(hearts_pat, inner, keep_clear), hem.difference(keep_clear)])
    P.append(Piece("heart-sweater", "Heart sweater", "body", ["valentines"], coat, hs_det,
                   "pink", "red", True))

    zig = LineString([(x, 70 + (5 if i % 2 else -5)) for i, x in enumerate(range(-64, 112, 8))]).buffer(1.6)
    bands = unary_union([box(-80, 81, 120, 83.4), box(-80, 56.6, 120, 59)])
    flakes = [wg.snowflake(x, y, 6.5, 2.0) for x, y in ((-20, 96), (14, 102), (2, 45), (40, 44), (76, 52))]
    trees = [soft(Polygon([(x - 6, y - 6), (x + 6, y - 6), (x, y + 7)]), 0.8) for x, y in ((40, 100), (-8, 92))]
    hol_det = unary_union([unary_union([zig, bands]).intersection(inner),
                           keep_inside(flakes + trees, inner, keep_clear)]).difference(keep_clear)
    P.append(Piece("holiday-sweater", "Holiday sweater", "body", ["holidays"], coat, hol_det,
                   "green", "white", True))

    hem_pts = [(x, 37 if i % 2 else 46) for i, x in enumerate(np.linspace(97, -3, 9))]
    cape_poly = Polygon([(-28, 104), (-14, 112), (4, 116), (20, 117), (56, 113), (84, 102), (98, 86),
                         (101, 62)] + hem_pts + [(-8, 62), (-20, 86)])
    cape = rnd(soft(cape_poly, 2), 1.5)
    cape = cape.difference(unary_union([hole("body"), hole("hand", extra=1.0)]))
    cape_in = cape.buffer(-1.8)
    cape_stars = [star(x, y, 9) for x, y in ((14, 96), (40, 70), (80, 64), (6, 58))] + [moon(46, 98, 7)]
    cape_det = keep_inside(cape_stars + [circ(-19, 100, 4.2)], cape_in, keep_clear)   # stars, moon, clasp
    P.append(Piece("cape", "Cape", "body", ["halloween"], cape, cape_det, "purple", "yellow", True))

    stole = cap((-26, 100), (-6, 42), 4.5)
    gown_det = unary_union([stole, sleeve]).intersection(inner).difference(keep_clear)
    P.append(Piece("grad-gown", "Graduation gown", "body", ["graduation"], coat, gown_det,
                   "navy", "yellow", True))

    # ================= WING ("hand") =================
    # Birthday balloons on strings
    balloons = [ell(86, 172, 19, 23, -14), ell(56, 190, 16, 20, 8), ell(108, 150, 15, 19, -26)]
    knots = [soft(Polygon([(x - 4, y), (x + 4, y), (x, y - 6)]), 1) for x, y in ((90, 150), (54, 171), (113, 132))]
    strings = [LineString(p).buffer(3.0) for p in (
        [(AX, AY), (70, 110), (80, 130), (90, 146)],
        [(AX, AY), (56, 118), (60, 146), (54, 168)],
        [(AX, AY), (84, 100), (100, 116), (112, 129)])]
    bal = rnd(unary_union(balloons + knots + strings + [grip]), 1.0).difference(hand_hole)
    shines = unary_union([ell(80, 182, 3.2, 6.5, 25), ell(51, 199, 2.8, 5.5, 20), ell(103, 158, 2.6, 5, 30)])
    P.append(Piece("balloons", "Balloons", "hand", ["birthday"], bal, shines, "red", "white"))

    # Valentine's big heart
    bh = heart(64, 94, 52)
    bigheart = bh.difference(hand_hole)
    P.append(Piece("big-heart", "Big heart", "hand", ["valentines"], bigheart,
                   heart(64, 101, 26).difference(hand_clear), "red", "pink"))

    # St. Patrick's shamrock
    sc_ = (74, 114)
    sham = rnd(unary_union([shamrock(*sc_, 24, stem=False), cap(sc_, (AX, AY), 3.4), grip]), 1.0)
    sham = sham.difference(hand_hole)
    veins = unary_union([cap(sc_, (sc_[0] + 15 * math.sin(math.radians(a)), sc_[1] + 15 * math.cos(math.radians(a))), 0.8)
                         for a in (0, 120, 240)])
    P.append(Piece("shamrock", "Shamrock", "hand", ["st-patricks"], sham,
                   veins.intersection(sham.buffer(-1.6)).difference(hand_clear), "green", "white"))

    # Spring egg basket
    basket = soft(Polygon([(44, 98), (92, 98), (86, 66), (50, 66)]), 4)
    handle = ring(ell(68, 98, 22, 24), 5).intersection(box(0, 99, 200, 200))
    eggs = [ell(56, 101, 6.5, 8.5, 10), ell(68, 103, 7, 9), ell(80, 101, 6.5, 8.5, -10)]
    egg_basket = rnd(unary_union([basket, handle] + eggs), 1.0).difference(hand_hole)
    weave = unary_union([box(40, y - 0.9, 96, y + 0.9) for y in (74, 82, 90)]).intersection(basket.buffer(-1.8))
    zz = unary_union([LineString([(e.centroid.x - 7 + 2.8 * k, e.centroid.y + (1.6 if k % 2 else -1.6))
                                  for k in range(6)]).buffer(0.8).intersection(e.buffer(-1.4)) for e in eggs])
    P.append(Piece("egg-basket", "Egg basket", "hand", ["spring"], egg_basket,
                   unary_union([weave, zz]).difference(hand_clear), "brown", "white"))

    # Halloween pumpkin bucket (friendly face)
    pk = pumpkin(76, 86)
    phandle = ring(ell(76, 92, 28, 26), 4.5).intersection(box(0, 97, 200, 200))
    bucket = rnd(unary_union([pk, phandle]), 1.0).difference(hand_hole)
    P.append(Piece("pumpkin-bucket", "Pumpkin bucket", "hand", ["halloween"], bucket,
                   pumpkin_face(78, 86).difference(hand_clear), "orange", "black"))

    # Holidays present
    gbox, glid, gbow = gift(68, 82, 46, 36)
    present = rnd(unary_union([gbox, glid, gbow]), 1.0).difference(hand_hole)
    ribbon = unary_union([box(70, 60, 77, 106), gbow.buffer(-1.6)])
    P.append(Piece("present", "Present", "hand", ["holidays"], present,
                   ribbon.intersection(present.buffer(-1.6)).difference(hand_clear), "blue", "yellow"))

    # Graduation diploma (rolled, held near one end)
    ang = 25
    ux, uy = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    cx, cy = AX + 14 * ux, AY + 14 * uy

    def place(g):
        return affinity.translate(affinity.rotate(g, ang, origin=(0, 0)), cx, cy)
    roll = place(soft(box(-38, -12, 38, 12), 11))
    diploma = roll.difference(hand_hole)
    ddet = unary_union([place(box(4, -12, 11, 12)),
                        place(unary_union([ell(7.5, 16, 6, 4, 30), ell(7.5, -16, 6, 4, -30)])),
                        place(ring(circ(-32, 0, 5.5), 2.0)), place(ring(circ(32, 0, 5.5), 2.0))])
    diploma = unary_union([diploma, place(unary_union([ell(7.5, 16, 6, 4, 30),
                                                       ell(7.5, -16, 6, 4, -30)]))]).difference(hand_hole)
    P.append(Piece("diploma", "Diploma", "hand", ["graduation"], diploma,
                   ddet.intersection(diploma.buffer(-1.4)).difference(hand_clear), "white", "red"))
    return P


# ------------------------------------------------------------------ card icons
def occasion_icon(kind, cx, cy):
    if kind == "birthday":
        t1 = soft(box(cx - 19, cy - 17, cx + 19, cy - 2), 3)
        t2 = soft(box(cx - 13, cy + 0, cx + 13, cy + 11), 3)
        candle = soft(box(cx - 2, cy + 13, cx + 2, cy + 21), 0.8)
        flame = wg.drop(cx, cy + 24.5, 2.4)
        wave = LineString([(cx - 17 + 4.25 * k, cy - 7 + (2 if k % 2 else -1)) for k in range(9)]).buffer(0.9)
        return unary_union([t1.difference(wave), t2, candle, flame])
    if kind == "valentines":
        return unary_union([heart(cx, cy, 34)])
    if kind == "st-patricks":
        return shamrock(cx, cy + 4, 15)
    if kind == "spring":        # daisy: separate petals so it reads at a glance
        fy = cy + 7
        petals = [affinity.translate(affinity.rotate(ell(0, 11, 4.2, 7), a, origin=(0, 0)), cx, fy)
                  for a in range(0, 360, 60)]
        flower_ = unary_union(petals).difference(circ(cx, fy, 6.6))
        return unary_union([flower_, circ(cx, fy, 5.0), cap((cx, fy - 18.5), (cx, cy - 22), 1.8),
                            ell(cx + 6.5, cy - 15, 6, 2.8, 30), ell(cx - 6.5, cy - 11, 6, 2.8, -30)])
    if kind == "halloween":
        return pumpkin(cx, cy - 2, 1.05).difference(pumpkin_face(cx, cy - 2, 1.05))
    if kind == "holidays":
        b, l, bow = gift(cx, cy - 4, 32, 26)
        rib = box(cx - 2.2, cy - 40, cx + 2.2, cy + 30)
        return unary_union([b.difference(rib), l.difference(rib), bow])
    if kind == "graduation":
        return grad_cap_icon(cx, cy, 1.15)
    raise ValueError(kind)
