#!/usr/bin/env python3
"""Standing 3D trophies for every STEAM lab challenge, 1st / 2nd / 3rd place.

Places look different at a glance, not just by color:
  1st  gold    3-step podium base, tallest column
  2nd  silver  2-step base, middle column
  3rd  bronze  1-step base, shortest column

Toppers (all 3D, all print with NO supports):
  paper-plane   dart plane flying off a dashed flight trail
  bridge        through-truss bridge on two piers
  egg-drop      an egg that just landed on a bullseye, parachute still above it
  robotics      robot with its arms up in victory
  science-fair  bubbling Erlenmeyer flask
  coding        open laptop with </> on the screen

Every trophy = black base + black column + plaque + topper, glued together.
Bases, columns and toppers are shared files (print the topper in the place's
color); plaques are per event and place.

  python models/trophies.py                         # all six events
  python models/trophies.py --events robotics --year 2027
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "models"))

import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from manifold3d import CrossSection, Manifold  # noqa: E402
from shapely import affinity  # noqa: E402
from shapely.geometry import LineString, Point, Polygon, box  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

import paper_plane_trophy as ppt  # noqa: E402
from printshop import export, geom, icons, printer, render, text  # noqa: E402

PLACES = {1: ("1ST PLACE", "gold"), 2: ("2ND PLACE", "silver-medal"), 3: ("3RD PLACE", "bronze")}
TIERS = [(124.0, 84.0, 30.0), (104.0, 68.0, 12.0), (84.0, 54.0, 12.0)]
TIERS_FOR = {1: 3, 2: 2, 3: 1}
RISER_H = {1: 90.0, 2: 66.0, 3: 42.0}
TRAIL_H = {1: 118.0, 2: 104.0, 3: 90.0}
PEG_D, PEG_H = 10.0, 8.0
SOCK_D, SOCK_H = 10.6, 8.8
PLAQUE = (104.0, 24.0, 2.4)
EVENTS = {
    "paper-plane": "PAPER PLANE CHALLENGE", "bridge": "BRIDGE BUILDING", "egg-drop": "EGG DROP CHALLENGE",
    "robotics": "ROBOTICS CHALLENGE", "science-fair": "SCIENCE FAIR", "coding": "CODING CHALLENGE",
}
mesh = geom.manifold_to_mesh


# ------------------------------------------------------------------ small helpers
def cube(x0, x1, y0, y1, z0, z1):
    return Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def rrect(w, d, r, cx=0.0, cy=0.0):
    return box(cx - w / 2, cy - d / 2, cx + w / 2, cy + d / 2).buffer(-r).buffer(r, quad_segs=12)


def slab(poly, z, t=0.01):
    return geom.extrude(poly, t, z)


def cyl(r, h, z0=0.0, x=0.0, y=0.0, r2=None, segs=96):
    return Manifold.cylinder(h, r, r if r2 is None else r2, segs).translate((x, y, z0))


def drop(r, x, y, z):
    """Ball with a 45-degree cone underneath (round on top, no supports needed)."""
    return Manifold.batch_hull([Manifold.sphere(r, 64).translate((x, y, z)),
                                Manifold.sphere(0.2, 8).translate((x, y, z - r * 1.414))])


def socket():
    return cyl(SOCK_D / 2, SOCK_H, -0.01)


def peg(z0):
    return cyl(PEG_D / 2, PEG_H - 1.0, z0 - 0.01) + cyl(PEG_D / 2, 1.05, z0 + PEG_H - 1.05, r2=PEG_D / 2 - 1.0)


def words(s, cap, cx, cy, font="bungee", max_w=None):
    g = text.text_geom(s, font)
    k = cap / text.cap_height(font)
    if max_w:
        k = min(k, max_w / (g.bounds[2] - g.bounds[0]))
    g = affinity.scale(g, k, k, origin=(0, 0))
    x0, y0, x1, y1 = g.bounds
    return affinity.translate(g, cx - (x0 + x1) / 2, cy - (y0 + y1) / 2)


def xz_prism(poly, t, y_center=0.0):
    """2D polygon drawn in (x, z), given thickness t along y."""
    return geom.extrude(poly, t, 0).rotate((90, 0, 0)).translate((0, y_center + t / 2, 0))


# ------------------------------------------------------------------ shared parts
def base(place, trail_slot=False):
    m, z = None, 0.0
    for i in range(TIERS_FOR[place]):
        w, d, h = TIERS[i]
        ov = 0.05 if i else 0.0                                 # overlap the tier below so they fuse
        t = geom.extrude_chamfered(rrect(w, d, 10 - 2 * i), h + ov, z - ov, chamfer=1.4)
        m = t if m is None else m + t
        z += h
    if trail_slot:
        m = m - Manifold.cube((30.6, ppt.TRAIL_T + 0.6, 26), center=True).translate((ppt.BASE_X0, 0, z))
    else:
        m = m + peg(z)
    pw, ph = PLAQUE[0] + 1.2, PLAQUE[1] + 1.2
    m = m - Manifold.cube((pw, 6, ph), center=True).translate((0, -TIERS[0][1] / 2 - 3 + PLAQUE[2] + 0.4,
                                                               TIERS[0][2] / 2))
    return m, z


def riser(h):
    bot, top = rrect(34, 34, 6), rrect(26, 26, 5)
    col = Manifold.batch_hull([slab(bot, 0), slab(top, h - 0.01)])
    band = Manifold.batch_hull([slab(rrect(30, 30, 6), h - 6), slab(rrect(30, 30, 6), h - 3)])
    col = col + band + peg(h)
    return col - socket()


def plaque(place_text, event, year):
    plate = rrect(PLAQUE[0], PLAQUE[1], 3)
    body = geom.extrude_rounded(plate, PLAQUE[2], 0, radius=0.6)
    line2 = f"{event} {year}".strip()
    det2d = unary_union([words(place_text, 8.0, 0, 4.6, max_w=PLAQUE[0] - 14),
                         words(line2, 5.0, 0, -6.2, max_w=PLAQUE[0] - 10),
                         plate.buffer(-1.6).difference(plate.buffer(-2.8))])
    det = geom.extrude_chamfered(det2d, 0.8, PLAQUE[2], chamfer=0.2)
    return mesh(body), geom.simplify(mesh(det))


# ------------------------------------------------------------------ toppers
# Each returns: list of (name, print_mesh, display_mesh, color_role, note).
# Display meshes sit with z = 0 on top of the column. color_role: "metal", "black", "white".
def topper_bridge():
    plat = geom.extrude_rounded(rrect(150, 50, 6), 10, 0, radius=1.5)
    for sx in (-1, 1):
        pier = Manifold.batch_hull([slab(rrect(20, 50, 3, sx * 62, 0), 10), slab(rrect(15, 44, 3, sx * 62, 0), 31.99)])
        plat = plat + pier + cyl(3, 4, 31.98, sx * 62, 0)
    plat = plat - socket()
    L, W, T = 140.0, 44.0, 4.0
    deck = geom.extrude_rounded(rrect(L, W, 3), T, 0, radius=0.8)
    for sx in (-1, 1):
        deck = deck - cyl(3.35, 3.6, -0.01, sx * 62, 0)
    xb = np.linspace(-62.5, 62.5, 6)
    xt = np.linspace(-50, 50, 5)
    lines = [LineString([(-70, T), (70, T)]), LineString([(-50, 32), (50, 32)]),
             LineString([(-70, T + 1), (-50, 32)]), LineString([(70, T + 1), (50, 32)])]
    for i, x in enumerate(xt):
        lines += [LineString([(xb[i], T), (x, 32)]), LineString([(xb[i + 1], T), (x, 32)])]
    truss = unary_union([ln.buffer(2.0, cap_style="round") for ln in lines]).intersection(box(-72, 0, 72, 34))
    bridge = deck
    for sy in (-1, 1):
        bridge = bridge + xz_prism(truss, 4.0, sy * (W / 2 - 2))
    for x in (-25, 0, 25):                               # top bracing at the truss nodes
        bridge = bridge + cube(x - 2.5, x + 2.5, -W / 2 + 2, W / 2 - 2, 30, 34)
        for sy in (-1, 1):                               # 45-degree knee braces: the bridge span drops to 18 mm
            knee = Polygon([(sy * 18.5, 21.5), (sy * 18.5, 30.5), (sy * 9.5, 30.5)])
            bridge = bridge + xz_prism(knee, 5.0).rotate((0, 0, 90)).translate((x, 0, 0))
    bd = mesh(bridge)
    bd_disp = bd.copy()
    bd_disp.apply_translation((0, 0, 36))
    return [("bridge-stand", mesh(plat), mesh(plat), "black", "piers + platform"),
            ("bridge", bd, bd_disp, "metal", "deck side down")]


def topper_egg_drop():
    tgt = geom.extrude_rounded(Point(0, 0).buffer(32, quad_segs=96), 10, 0, radius=1.5) - socket()
    rings = unary_union([Point(0, 0).buffer(6.5, quad_segs=48),
                         Point(0, 0).buffer(17.5, quad_segs=96).difference(Point(0, 0).buffer(13.5, quad_segs=96)),
                         Point(0, 0).buffer(28.5, quad_segs=96).difference(Point(0, 0).buffer(24.5, quad_segs=96))])
    tgt_det = geom.extrude_chamfered(rings, 1.0, 10, chamfer=0.3)
    rx, rz, cut = 17.0, 23.0, 17.0
    egg = Manifold.sphere(1.0, 96).scale((rx, rx, rz)) ^ cube(-30, 30, -30, 30, -cut, 40)
    egg = egg.translate((0, 0, cut))
    egg_top = cut + rz
    ST = 4.0                                             # string thickness + width
    for ang in (0, 90):
        egg = egg - cube(-8.3, 8.3, -ST / 2 - 0.2, ST / 2 + 0.2, egg_top - 6, egg_top + 2).rotate((0, 0, ang))
    # harness: two flat V pieces that cross-lap at the bottom tab; strings 3.2 wide
    hh = 44.0
    def harness(slot_from_top):
        strings = unary_union([LineString([(s * 5, 6), (s * 29, hh)]).buffer(ST / 2) for s in (1, -1)])
        tabs = [box(-8, 0, 8, 7)] + [box(s * 29 - ST / 2, hh - 0.5, s * 29 + ST / 2, hh + 6) for s in (1, -1)]
        g = unary_union([strings] + tabs)
        lw = ST / 2 + 0.15
        lap = box(-lw, 3.5, lw, 8) if slot_from_top else box(-lw, -1, lw, 3.5)
        return g.difference(lap)
    hA, hB = harness(True), harness(False)
    canopy_r = 38.0
    lobes = unary_union([Point(canopy_r * math.cos(math.radians(a)), canopy_r * math.sin(math.radians(a))).buffer(
        10, quad_segs=24) for a in range(0, 360, 45)])
    outline = Point(0, 0).buffer(canopy_r - 4, quad_segs=96).union(lobes).buffer(-2).buffer(2, quad_segs=12)
    prof = CrossSection([[(0, 0), (1.0, 0)] + [(math.cos(t), math.sin(t) * 0.6) for t in np.linspace(0, math.pi / 2, 24)]
                         + [(0, 0.6)]])
    dome = prof.revolve(96).scale((canopy_r + 8, canopy_r + 8, 40)) ^ geom.extrude(outline, 40, 0)
    dome = dome + cyl(3.5, 5, 23.5)
    dome = dome - cyl(19.0, 19.0, -0.01, r2=0.0)          # 45-degree cone under the canopy: lighter, no supports
    sw = ST / 2 + 0.2
    for ang in (0, 90, 180, 270):
        x, y = 29 * math.cos(math.radians(ang)), 29 * math.sin(math.radians(ang))
        dome = dome - cube(-sw, sw, -sw - 0.2, sw + 0.2, -0.01, 6.5).rotate((0, 0, ang)).translate((x, y, 0))
    hA_print = mesh(geom.extrude(hA, ST, 0))
    hB_print = mesh(geom.extrude(hB, ST, 0))

    def stand(m, rot_z, z0):
        m = m.copy()
        m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(90), (1, 0, 0)))
        m.apply_translation((0, ST / 2, 0))
        m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(rot_z), (0, 0, 1)))
        m.apply_translation((0, 0, z0))
        return m
    z_egg = 11.0
    z_h = z_egg + egg_top - 6
    egg_m, dome_m = mesh(egg), mesh(dome)
    disp = []
    for m, z in ((egg_m, z_egg), (dome_m, z_h + hh + 0.5)):
        mm = m.copy()
        mm.apply_translation((0, 0, z))
        disp.append(mm)
    return [("egg-target", mesh(tgt), mesh(tgt), "metal", "rings: swap to black at 10.20 mm"),
            ("egg-target-rings", mesh(tgt_det), mesh(tgt_det), "black", None),
            ("egg", egg_m, disp[0], "white", "flat end down"),
            ("parachute-strings-a", hA_print, stand(hA_print, 0, z_h), "metal", "flat"),
            ("parachute-strings-b", hB_print, stand(hB_print, 90, z_h), "metal", "flat"),
            ("parachute", dome_m, disp[1], "metal", "flat side down")]


def topper_robot():
    r = geom.extrude_rounded(rrect(64, 46, 8), 10, 0, radius=1.5)            # stand
    for sx in (-1, 1):
        r = r + geom.extrude_rounded(rrect(18, 26, 5, sx * 12, -2), 7, 9.99, radius=1.5)   # feet
        r = r + cube(sx * 12 - 5, sx * 12 + 5, -6, 6, 16.9, 33.1)                         # legs
    r = r + Manifold.batch_hull([slab(box(-17, -6, 17, 6), 33), slab(rrect(44, 28, 4), 41)])  # hips (45 deg)
    r = r + geom.extrude(rrect(44, 28, 4), 30, 41)                                       # body
    r = r - cube(-13, 13, -14.5, -12.8, 50, 66)                                          # chest panel
    for x in (-7, 7):
        r = r + cube(x - 2.3, x + 2.3, -13.6, -12.6, 55, 60)                             # lights
    r = r + cyl(2.6, 1.2).rotate((90, 0, 0)).translate((0, -12.6, 61))                    # button
    for sx in (-1, 1):
        lo, hi = sorted((sx * 21, sx * 30))
        lo2, hi2 = sorted((sx * 21, sx * 22))
        r = r + Manifold.batch_hull([slab(box(lo, -7, hi, 7), 71), slab(box(lo2, -7, hi2, 7), 62)])   # shoulders
        arm = cube(-4.5, 4.5, -5, 5, 0, 30).rotate((0, sx * 25, 0)).translate((sx * 25.5, 0, 66))
        tip_x, tip_z = sx * (25.5 + 30 * math.sin(math.radians(25))), 66 + 30 * math.cos(math.radians(25))
        claw = Point(0, 0).buffer(7, quad_segs=24).difference(Point(0, 0).buffer(3.8, quad_segs=24))
        claw = claw.difference(box(-2.6, 0, 2.6, 9))
        r = r + arm + xz_prism(claw, 9).translate((tip_x, 0, tip_z + 3))
    r = r + cube(-15, 15, -11, 11, 70.9, 75.1)                                           # neck
    r = r + geom.extrude_rounded(rrect(36, 28, 5), 26, 75, radius=2.0)                    # head
    for x in (-8.5, 8.5):
        r = r - cyl(4.6, 3).rotate((90, 0, 0)).translate((x, -12.0, 92))                  # eye sockets
        r = r + cyl(1.8, 2.6).rotate((90, 0, 0)).translate((x, -11.8, 92))               # pupils
    for z in (80.5, 83.5, 86.5):
        r = r - cube(-8, 8, -14.6, -13.0, z - 0.8, z + 0.8)                               # mouth grille
    for sx in (-1, 1):                                                                  # ears (short, tapered)
        ear = cyl(4.2, 3.0, r2=3.4).rotate((0, 90, 0))
        r = r + (ear.translate((17.9, 0, 88)) if sx > 0 else ear.rotate((0, 0, 180)).translate((-17.9, 0, 88)))
    r = r + cyl(1.7, 12, 100.9) + drop(3.8, 0, 0, 115.5)                                # antenna
    r = r - socket()
    rm = mesh(r)
    return [("robot", rm, rm, "metal", "stands as shown")]


def topper_flask():
    def cone_r(z):                                       # outer radius of the flask's cone at height z
        return 30 - (z - 3.5) * 19.5 / 48.5
    pts = [(0, 0), (28, 0), (30, 2), (30, 3.5), (10.5, 52), (10.5, 69.5), (13, 72), (13, 76), (0, 76)]
    f = CrossSection([pts]).revolve(128)
    band = [(10, 19.0), (cone_r(19.0) - 0.4, 19.0), (cone_r(20.5) + 1.2, 20.5), (cone_r(22.0) + 1.2, 22.0), (10, 22.0)]
    f = f + CrossSection([band]).revolve(128)              # liquid line (45-degree underside)
    for z in (30, 38, 46):                               # measuring marks
        rr = cone_r(z)
        f = f - cube(-7, 7, -rr - 2, -rr + 0.7, z - 0.6, z + 0.6)
    for ang, z, br in ((-104, 8.5, 2.8), (-78, 14.0, 2.2), (-96, 16.8, 1.6), (-30, 11.0, 2.4),
                       (150, 9.5, 2.6), (60, 14.0, 2.0)):  # bubbles in the liquid
        rr = cone_r(z) - 0.4
        f = f + Manifold.sphere(br, 32).translate((rr * math.cos(math.radians(ang)), rr * math.sin(math.radians(ang)), z))
    f = f + drop(7.0, 0, 0, 82.0) + drop(5.2, -5.5, 0, 91.5) + drop(3.8, -2.0, 0, 98.6)  # bubbling out the top
    f = f - socket()
    fm = mesh(f)
    return [("flask", fm, fm, "metal", "stands as shown")]


def topper_laptop():
    W, D = 84.0, 58.0
    lap = geom.extrude_rounded(rrect(W, D, 5), 10, 0, radius=1.5)
    keys = [rrect(5.6, 5.6, 1.2, -W / 2 + 10.5 + c * 7, D / 2 - 14 - r * 7) for r in range(4) for c in range(10)]
    keys.append(rrect(34, 5.6, 1.2, 0, D / 2 - 14 - 4 * 7))
    lap = lap + geom.extrude(unary_union(keys), 1.0, 9.99)
    lap = lap - geom.extrude(rrect(22, 12, 2, 0, -D / 2 + 9), 1, 9.4)
    # screen in local coords: x across, z up, front face at y = 0, thickness 6 toward +y
    scr2d = rrect(W, 58, 5)
    scr = xz_prism(affinity.translate(scr2d, 0, 29), 6.0, 3.0)
    disp2d = rrect(W - 10, 46, 2).buffer(0)
    scr = scr - xz_prism(affinity.translate(disp2d, 0, 31), 1.6, -0.2)
    glyph = words("</>", 22, 0, 31, max_w=58)
    scr = scr + xz_prism(glyph, 1.8, -0.0)
    scr = scr.rotate((-14, 0, 0)).translate((0, D / 2 - 7, 10))
    lap = lap + scr + cyl(3.5, W - 16, 0, 0, 0).rotate((0, 90, 0)).translate((-(W - 16) / 2, D / 2 - 5, 11))
    lap = lap - socket()
    lm = mesh(lap)
    return [("laptop", lm, lm, "metal", "stands as shown")]


TOPPERS = {"bridge": topper_bridge, "egg-drop": topper_egg_drop, "robotics": topper_robot,
           "science-fair": topper_flask, "coding": topper_laptop}


# ------------------------------------------------------------------ build + export
def color_of(role, place):
    return {"metal": PLACES[place][1], "black": "black", "white": "white"}[role]


def trophy_scene(event, place, parts, plaque_meshes, year):
    """Assembled meshes for one trophy (display), with base + plaque + column."""
    C = printer.color_hex
    pc = C(PLACES[place][1])
    is_plane = event == "paper-plane"
    b, top = base(place, trail_slot=is_plane)
    scene = [(mesh(b), C("black"))]
    pb, pd = plaque_meshes

    def front(m):
        m = m.copy()
        m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(90), (1, 0, 0)))
        m.apply_translation((0, -TIERS[0][1] / 2 + PLAQUE[2] + 0.4, TIERS[0][2] / 2))
        return m
    scene += [(front(pb), pc), (front(pd), C("black"))]
    if is_plane:
        H = TRAIL_H[place]
        tr_shape, tr_dash = ppt.trail(H)
        trb = mesh(geom.extrude_rounded(tr_shape, ppt.TRAIL_T, 0, radius=1.4))
        trd = mesh(geom.extrude_chamfered(tr_dash, ppt.DETAIL, ppt.TRAIL_T, chamfer=0.3))
        for m, c in ((trb, C("white")), (trd, pc)):
            m = m.copy()
            m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(90), (1, 0, 0)))
            m.apply_translation((0, ppt.TRAIL_T / 2, top))
            scene.append((m, c))
        rot, move, *_ = ppt.plane_pose(H)
        pl = mesh(ppt.plane())
        pl.apply_transform(rot)
        pl.apply_translation(move + np.array([0, 0, top]))
        scene.append((pl, pc))
        return scene, (trb, trd)
    rh = RISER_H[place]
    col = mesh(riser(rh))
    col.apply_translation((0, 0, top))
    scene.append((col, C("black")))
    for name, _, disp, role, _ in parts:
        m = disp.copy()
        m.apply_translation((0, 0, top + rh))
        scene.append((m, C(color_of(role, place))))
    return scene, None


def shelf_pack(groups, width=560.0, gap=14.0):
    """Lay groups of meshes out in rows on z=0 for a 'how it prints' picture.
    Each group (e.g. a plaque and its raised text) moves together."""
    out, x, y, row_d = [], 0.0, 0.0, 0.0
    for g in groups:
        lo = np.min([m.bounds[0] for m, _ in g], axis=0)
        hi = np.max([m.bounds[1] for m, _ in g], axis=0)
        w, d = hi[0] - lo[0], hi[1] - lo[1]
        if x > 0 and x + w > width:
            x, y, row_d = 0.0, y - row_d - gap, 0.0
        for m, c in g:
            mm = m.copy()
            mm.apply_translation((x - lo[0], y - hi[1], -lo[2]))
            out.append((mm, c))
        x += w + gap
        row_d = max(row_d, d)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--events", default=",".join(EVENTS))
    p.add_argument("--places", default="1,2,3")
    p.add_argument("--year", default="")
    p.add_argument("--out", default=None)
    p.add_argument("--no-render", action="store_true")
    a = p.parse_args(argv)
    out = Path(a.out) if a.out else ROOT / "output" / "trophies"
    (out / "shared").mkdir(parents=True, exist_ok=True)
    (out / "previews").mkdir(parents=True, exist_ok=True)
    C = printer.color_hex
    events = [e for e in a.events.split(",") if e]
    places = [int(x) for x in a.places.split(",")]
    tag = {1: "1st", 2: "2nd", 3: "3rd"}
    report, pngs, hero = [], [], []

    # shared bases + columns
    for pl in places:
        for slot in (False, True):
            b, _ = base(pl, trail_slot=slot)
            name = f"base-{tag[pl]}" + ("-trail-slot" if slot else "")
            r = export.save_plate(export.Plate(name, [export.Part(name, mesh(b), C("black"), "black PLA")]),
                                  out / "shared", "base")
            report.append(r)
        r = export.save_plate(export.Plate(f"column-{tag[pl]}", [export.Part("column", mesh(riser(RISER_H[pl])),
                                                                             C("black"), "black PLA")]),
                              out / "shared", "column")
        report.append(r)

    cname = {"gold": "gold", "silver-medal": "silver", "bronze": "bronze"}
    notes = ["# Challenge trophies", "",
             "Every trophy = **base + column + topper + plaque**, glued with super glue. Everything prints with",
             "**no supports** (0.20 mm layers, 3 walls, 15% infill). Bases and columns are black.", "",
             "Topper files are shared by all three places: print the topper in **gold** for 1st, **silver** for",
             "2nd, **bronze** for 3rd. The base and column tell the places apart even from across the room:", "",
             "| Place | Color | Base (steps) | Column |", "|---|---|---|---|"]
    for pl in places:
        notes.append(f"| {tag[pl]} | {cname[PLACES[pl][1]]} | `shared/base-{tag[pl]}.stl` ({TIERS_FOR[pl]}) | "
                     f"`shared/column-{tag[pl]}.stl` ({RISER_H[pl]:.0f} mm) |")
    notes += ["", "The paper plane trophy uses `shared/base-<place>-trail-slot.stl` and no column.",
              f"Plaques: start with the place color, add a color change to black at **{PLAQUE[2] + printer.LAYER:.2f} mm**.",
              "Each event folder also has `*__multicolor.3mf` files if you have an AMS.", ""]

    for ev in events:
        evdir = out / ev
        evdir.mkdir(parents=True, exist_ok=True)
        parts = TOPPERS[ev]() if ev in TOPPERS else []
        notes += [f"## {EVENTS[ev].title()}", "", "| File | Color | How |", "|---|---|---|"]
        for name, pm, _, role, how in parts:
            if name == "egg-target-rings":
                continue
            plist = [export.Part(name, geom.simplify(pm), C(color_of(role, 1)), role)]
            if name == "egg-target":
                plist.append(export.Part("egg-target-rings", next(x[1] for x in parts if x[0] == "egg-target-rings"),
                                         C("black"), "black"))
            r = export.save_plate(export.Plate(name, plist), evdir, name)
            report.append(r)
            col = "gold / silver / bronze" if role == "metal" else role
            notes.append(f"| `{ev}/{name}.stl` | {col} | {how} |")
        if ev == "paper-plane":
            plm = mesh(ppt.plane())
            plm.apply_transform(trimesh.transformations.rotation_matrix(math.pi, (1, 0, 0)))
            report.append(export.save_plate(export.Plate("plane", [export.Part("plane", plm, C("gold"), "metal")]),
                                            evdir, "plane"))
            notes.append(f"| `{ev}/plane.stl` | gold / silver / bronze | wings down |")
        scenes = {}
        for pl in places:
            pq = plaque(PLACES[pl][0], EVENTS[ev], a.year)
            report.append(export.save_plate(export.Plate(f"plaque-{tag[pl]}", [
                export.Part("plaque", pq[0], C(PLACES[pl][1]), PLACES[pl][1]),
                export.Part("plaque-text", pq[1], C("black"), "black")]), evdir, "plaque"))
            scene, trail = trophy_scene(ev, pl, parts, pq, a.year)
            scenes[pl] = scene
            if trail is not None:
                report.append(export.save_plate(export.Plate(f"trail-{tag[pl]}", [
                    export.Part("trail", trail[0], C("white"), "white"),
                    export.Part("trail-dashes", trail[1], C(PLACES[pl][1]), PLACES[pl][1])]), evdir, "trail"))
                notes.append(f"| `{ev}/trail-{tag[pl]}.stl` | white, swap to {cname[PLACES[pl][1]]} at "
                             f"{ppt.TRAIL_T + printer.LAYER:.2f} mm | flat |")
        notes += [f"| `{ev}/plaque-{tag[pl]}.stl` | {cname[PLACES[pl][1]]}, swap to black | flat |" for pl in places]
        tall = {pl: max(m.bounds[1][2] for m, _ in sc) / 10 for pl, sc in scenes.items()}
        notes += ["", "Finished height: " + ", ".join(f"{tag[pl]} {tall[pl]:.0f} cm" for pl in places), ""]
        if not a.no_render:
            offsets = {2: -150.0, 1: 0.0, 3: 150.0}
            podium = []
            for pl, scene in scenes.items():
                for m, c in scene:
                    m = m.copy()
                    m.apply_translation((offsets[pl], 0, 0))
                    podium.append((m, c))
            pngs += render.render(podium, out / "previews" / f"{ev}-podium", views=[("front", -90, 8)],
                                  size=(1800, 1050))
            if 1 in scenes:
                pngs += render.render(scenes[1], out / "previews" / f"{ev}-1st", views=[("angle", -50, 16)],
                                      size=(1000, 1200))
                hero.append(scenes[1])
    if not a.no_render and len(hero) > 1:
        row = []
        for i, scene in enumerate(hero):
            for m, c in scene:
                m = m.copy()
                m.apply_translation((i * 150.0, 0, 0))
                row.append((m, c))
        pngs += render.render(row, out / "all-gold", views=[("front", -90, 8)], size=(2200, 900))
    if not a.no_render:                                   # "how it prints": every gold part lying flat
        flat = [[(mesh(base(1)[0]), C("black"))], [(mesh(riser(RISER_H[1])), C("black"))]]
        pq = plaque(PLACES[1][0], EVENTS[events[0]], a.year)
        flat.append([(pq[0], C("gold")), (pq[1], C("black"))])
        if "paper-plane" in events:
            plm = mesh(ppt.plane())
            plm.apply_transform(trimesh.transformations.rotation_matrix(math.pi, (1, 0, 0)))
            tr_shape, tr_dash = ppt.trail(TRAIL_H[1])
            flat += [[(plm, C("gold"))],
                     [(mesh(geom.extrude_rounded(tr_shape, ppt.TRAIL_T, 0, radius=1.4)), C("white")),
                      (mesh(geom.extrude_chamfered(tr_dash, ppt.DETAIL, ppt.TRAIL_T, chamfer=0.3)), C("gold"))]]
        for ev in events:
            for name, pm, _, role, _ in TOPPERS.get(ev, lambda: [])():
                if name == "egg-target-rings":
                    flat[-1].append((pm, C("black")))     # rides with the target printed just before it
                else:
                    flat.append([(pm, C(color_of(role, 1)))])
        pngs += render.render(shelf_pack(flat, width=600), out / "previews" / "how-it-prints",
                              views=[("plate", -70, 42)], size=(1800, 1100))
    notes += ["## Put it together", "",
              "1. Glue the column onto the peg on top of the base (or the trail into the slot for the plane).",
              "2. Glue the plaque into the pocket on the front of the base.",
              "3. Glue the topper onto the peg on top of the column.",
              "Egg drop: strings A and B cross-lap at the bottom; push them into the cross slot in the egg, then",
              "press the parachute onto their tops. Bridge: the bridge sits on the two little pegs on the piers."]
    (out / "PRINT_NOTES.md").write_text("\n".join(notes) + "\n")
    bad = [r["plate"] for r in report if r["not_watertight"]]
    too_big = [r["plate"] for r in report if max(r["size_mm"][:2]) > 246]
    print(json.dumps({"out": str(out), "files": len(report), "not_watertight": bad, "too_big": too_big,
                      "previews": [str(x) for x in pngs]}, indent=1))


if __name__ == "__main__":
    main()
