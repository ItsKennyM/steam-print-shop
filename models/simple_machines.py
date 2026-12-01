#!/usr/bin/env python3
"""E for Engineering: six WORKING simple machines for the lab shelf.

  lever           seesaw beam with a ruler + 5 notches (move the fulcrum), stackable weights
  inclined plane  20-degree ramp with the angle marked, a roller and a slider block
  wedge           a real doorstop
  screw           giant bolt + nut that actually thread together (8 mm pitch)
  wheel & axle    ship's-wheel windlass: turn the wheel, the drum winds string, the bucket rises
  pulley          grooved wheel on a tower, string over the top lifts a weight

Every part prints with NO supports. Labeled parts are two colors with one
filament swap. Uprights print flat and push into slots in their base (add a
drop of glue). You need string or yarn for the windlass and the pulley.

  python models/simple_machines.py
  python models/simple_machines.py --only screw,pulley
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from manifold3d import CrossSection, Manifold  # noqa: E402
from shapely import affinity  # noqa: E402
from shapely.geometry import LineString, Point, Polygon, box  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

from printshop import export, geom, printer, render, text  # noqa: E402

T_BASE = 8.0
DETAIL = 1.2
POST_T = 10.0
FIT = 0.2               # per side, slots and tabs
COL = dict(base="orange", label="white", frame="gray", moving="blue", weight="red", accent="yellow",
           ramp="orange", wedge="orange")
mesh = geom.manifold_to_mesh


# ------------------------------------------------------------------ helpers
def rrect(w, h, r, cx=0.0, cy=0.0):
    return box(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2).buffer(-r).buffer(r, quad_segs=12)


def words(s, cap, cx, cy, font="bungee", max_w=None):
    g = text.text_geom(s, font)
    k = cap / text.cap_height(font)
    if max_w:
        k = min(k, max_w / (g.bounds[2] - g.bounds[0]))
    g = affinity.scale(g, k, k, origin=(0, 0))
    x0, y0, x1, y1 = g.bounds
    return affinity.translate(g, cx - (x0 + x1) / 2, cy - (y0 + y1) / 2)


def hexagon(af):
    r = af / math.sqrt(3)
    return Polygon([(r * math.cos(math.radians(60 * k)), r * math.sin(math.radians(60 * k))) for k in range(6)])


def cyl(r, h, z0=0.0, x=0.0, y=0.0, r2=None):
    return Manifold.cylinder(h, r, r if r2 is None else r2, 96).translate((x, y, z0))


def tf(m, rot=None, move=(0, 0, 0)):
    """Copy a print-oriented trimesh into the assembled scene. rot = (axis, degrees) or list of them."""
    m = m.copy()
    for axis, deg in ([rot] if rot and isinstance(rot[0], str) else (rot or [])):
        v = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[axis]
        m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(deg), v))
    m.apply_translation(move)
    return m


def flat_to_xz(m, y_center=0.0, z0=T_BASE, thickness=None):
    """A flat-printed profile piece (profile in XY, thickness Z) stood up in the XZ plane.
    Pass the BODY's thickness for its raised details so they land on the front face."""
    t = thickness if thickness is not None else m.bounds[1][2] - m.bounds[0][2]
    return tf(m, ("x", 90), (0, y_center + t / 2, z0))


def base_plate(w, d, label, slots=(), pockets=(), label_cap=9.0):
    """Base with a raised name on the front. slots: (cx, cy, sx, sy) rectangular pockets for tabs."""
    plan = rrect(w, d, 10)
    body = geom.extrude_rounded(plan, T_BASE, 0, radius=2.0)
    for cx, cy, sx, sy in slots:
        body = body - geom.extrude(box(cx - sx / 2 - FIT, cy - sy / 2 - FIT, cx + sx / 2 + FIT, cy + sy / 2 + FIT),
                                   7.0, T_BASE - 6.0)
    for g, depth in pockets:
        body = body - geom.extrude(g, depth + 1, T_BASE - depth)
    lab = words(label, label_cap, 0, -d / 2 + 11, max_w=w - 24)
    border = plan.buffer(-3).difference(plan.buffer(-4.6))
    det = geom.extrude_chamfered(unary_union([lab, border]), DETAIL, T_BASE, chamfer=0.4)
    return mesh(body), mesh(det)


def post_profile(height, width=28.0, cradle_d=None, tab_w=24.0, tab_d=6.0):
    """Upright (2D, y up from the base top). U-cradle on top holds an axle; tab goes in a base slot."""
    body = box(-width / 2, 0, width / 2, height).buffer(-5).buffer(5, quad_segs=10)
    body = body.union(box(-width / 2, 0, width / 2, height / 2))
    if cradle_d:
        cy = height - cradle_d / 2 - 4
        body = body.difference(unary_union([Point(0, cy).buffer(cradle_d / 2, quad_segs=24),
                                            box(-cradle_d / 2, cy, cradle_d / 2, height + 1)]))
    tab = box(-tab_w / 2, -tab_d, tab_w / 2, 0.5)
    return unary_union([body, tab]), (height - cradle_d / 2 - 4 if cradle_d else None)


def flat_piece(profile, thickness, radius=1.2):
    return mesh(geom.extrude_rounded(profile, thickness, 0, radius=radius))


# ------------------------------------------------------------------ 1. lever
def lever():
    beam_l, beam_w, beam_t = 220.0, 34.0, 8.0
    ful_t = 30.0
    ful = Polygon([(-32, 0), (32, 0), (0, 40)]).buffer(-2.5).buffer(2.5, quad_segs=12)
    ful = unary_union([ful, box(-15, -6, 15, 0.5)])
    fulcrum = flat_piece(ful, ful_t, 1.6)
    base, base_det = base_plate(180, 70, "LEVER", slots=[(0, 8, 30, ful_t)])

    beam = geom.extrude_rounded(rrect(beam_l, beam_w, 6), beam_t, 0, radius=1.6)
    notch_x = [-40, -20, 0, 20, 40]
    for x in notch_x:                       # 90-degree V notches underneath (on the build plate)
        v = CrossSection([[(x - 3.8, -0.1), (x + 3.8, -0.1), (x, 3.7)]])
        beam = beam - v.extrude(beam_w + 2).rotate((90, 0, 0)).translate((0, beam_w / 2 + 1, 0))
    ticks = []
    for x in range(-100, 101, 10):
        ln = 7 if x % 20 == 0 else 4
        ticks.append(box(x - 0.7, -beam_w / 2 + 2.5, x + 0.7, -beam_w / 2 + 2.5 + ln))
    dots = [Point(x, beam_w / 2 - 6).buffer(2.2, quad_segs=12) for x in notch_x]
    labels = [words("LOAD", 5.5, -88, 7, "fredoka"), words("EFFORT", 5.5, 85, 7, "fredoka")]
    beam_det = geom.extrude_chamfered(unary_union(ticks + dots + labels), DETAIL, beam_t, chamfer=0.3)

    w = 32.0
    blk = geom.extrude_rounded(rrect(w, w, 4), 14, 0, radius=2.0)
    blk = blk + cyl(3.8, 3.0, 14 - 0.3)                    # stacking peg on top
    blk = blk - cyl(4.3, 3.6, -0.01)                       # socket underneath
    weight = mesh(blk)

    parts = {
        "lever-base": (base, base_det, COL["base"], COL["label"], T_BASE),
        "lever-fulcrum": (fulcrum, None, COL["frame"], None, None),
        "lever-beam": (mesh(beam), mesh(beam_det), COL["moving"], COL["label"], beam_t),
        "lever-weight-x4": (weight, None, COL["weight"], None, None),
    }
    # assembled: 2 weights at 40 mm on the left balance 1 weight at 80 mm on the right
    apex = T_BASE + 40
    beam_z = apex - 3.7 + 0.6
    scene = [(base, C(COL["base"])), (base_det, C(COL["label"])),
             (flat_to_xz(fulcrum, 8), C(COL["frame"])),
             (tf(mesh(beam), move=(0, 0, beam_z)), C(COL["moving"])),
             (tf(mesh(beam_det), move=(0, 0, beam_z)), C(COL["label"]))]
    for x, n in ((-40, 2), (80, 1)):
        for k in range(n):
            scene.append((tf(weight, move=(x, 0, beam_z + beam_t + k * 14)), C(COL["weight"])))
    return parts, scene, ["Move the beam so a different notch sits on the fulcrum.",
                          "Try it: 2 weights at 40 mm balance 1 weight at 80 mm."]


# ------------------------------------------------------------------ 2. inclined plane
def inclined_plane():
    L, ang, thick = 188.0, 20.0, 60.0
    hgt = L * math.tan(math.radians(ang))
    tri = Polygon([(0, 0), (L, 0), (0, hgt)])
    ramp = geom.extrude_rounded(tri.buffer(-2).buffer(2, quad_segs=10), thick, 0, radius=2.0)
    arc = Point(L, 0).buffer(44, quad_segs=48).difference(Point(L, 0).buffer(41.8, quad_segs=48))
    arc = arc.intersection(tri.buffer(-2.5))
    det2d = unary_union([words("INCLINED PLANE", 7.0, 62, 12, max_w=110), arc,
                         words(f"{ang:.0f}°", 6.0, L - 58, 6.5, "fredoka")]).intersection(tri.buffer(-2.0))
    ramp_det = geom.extrude_chamfered(det2d, DETAIL, thick, chamfer=0.3)
    roller = mesh(cyl(14, 50))
    slider = mesh(geom.extrude_rounded(rrect(42, 30, 6), 16, 0, radius=2.0))
    parts = {
        "ramp": (mesh(ramp), mesh(ramp_det), COL["ramp"], COL["label"], thick),
        "ramp-roller": (roller, None, COL["weight"], None, None),
        "ramp-slider": (slider, None, COL["moving"], None, None),
    }
    s = math.radians(ang)
    rx = 60.0
    ry = hgt - rx * math.tan(s)
    roll_c = (rx + 14 * math.sin(s), ry + 14 * math.cos(s))
    scene = [(flat_to_xz(mesh(ramp), 0, 0, thick), C(COL["ramp"])),
             (flat_to_xz(mesh(ramp_det), 0, 0, thick), C(COL["label"])),
             (tf(roller, ("x", 90), (roll_c[0], 25, roll_c[1])), C(COL["weight"])),
             (tf(slider, move=(L + 30, 0, 0)), C(COL["moving"]))]
    return parts, scene, ["Let the roller go from the top. Then try the slider block: which is faster?",
                          "Push the slider up the ramp, then lift it straight up: which takes more force?"]


# ------------------------------------------------------------------ 3. wedge
def wedge():
    L, H, thick = 150.0, 30.0, 44.0
    pts = [(0, 1.2)]
    for x in np.arange(6, L - 20, 6):          # little grip teeth on the bottom
        pts += [(x - 3, 0), (x, 1.2)]
    pts += [(L, 1.2), (0, H)]
    prof = Polygon(pts).buffer(-1.5).buffer(1.5, quad_segs=10)
    body = geom.extrude_rounded(prof, thick, 0, radius=1.6)
    arrow = unary_union([LineString([(80, 8.5), (112, 8.5)]).buffer(1.4),
                         Polygon([(112, 4.5), (120, 8.5), (112, 12.5)])])
    det2d = unary_union([words("WEDGE", 9.0, 34, 11.5), arrow]).intersection(prof.buffer(-2.0))
    det = geom.extrude_chamfered(det2d, DETAIL, thick, chamfer=0.3)
    parts = {"wedge": (mesh(body), mesh(det), COL["wedge"], COL["label"], thick)}
    scene = [(flat_to_xz(mesh(body), 0, 0, thick), C(COL["wedge"])),
             (flat_to_xz(mesh(det), 0, 0, thick), C(COL["label"]))]
    return parts, scene, ["It's a real doorstop: slide the thin end under a door."]


# ------------------------------------------------------------------ 4. screw
PITCH, R_MIN, DEPTH = 8.0, 12.0, 3.0


def thread_section(offset=0.0, n=360):
    pts = []
    for i in range(n):
        u = i / n
        p = 0.0 if u < 0.125 else (u - 0.125) / 0.375 if u < 0.5 else 1.0 if u < 0.625 else 1 - (u - 0.625) / 0.375
        r = R_MIN + DEPTH * p + offset
        pts.append((r * math.cos(2 * math.pi * u), r * math.sin(2 * math.pi * u)))
    return CrossSection([pts])


def threaded(length, offset=0.0):
    turns = length / PITCH
    return thread_section(offset).extrude(length, int(turns * 72), 360.0 * turns)


def screw():
    head_af, head_h, shank = 44.0, 12.0, 88.0
    head = geom.extrude_chamfered(hexagon(head_af), head_h, 0, chamfer=1.6)
    rod = threaded(shank).translate((0, 0, head_h - 0.2))
    tip = cyl(R_MIN + DEPTH + 1, shank - 4, head_h - 0.3) + cyl(R_MIN + DEPTH + 1, 4.2, head_h + shank - 4.3,
                                                                  r2=R_MIN - 0.5)
    bolt = head + (rod ^ tip)
    nut_af, nut_h, clr = 48.0, 20.0, 0.6
    nut = geom.extrude_chamfered(hexagon(nut_af), nut_h, 0, chamfer=1.6)
    nut = nut - threaded(nut_h + 2 * PITCH, clr).translate((0, 0, -PITCH))
    cs = R_MIN + DEPTH + clr
    nut = nut - cyl(cs + 1.6, 1.6, -0.01, r2=cs) - cyl(cs, 1.6, nut_h - 1.59, r2=cs + 1.6)
    base, base_det = base_plate(120, 90, "SCREW", pockets=[(affinity.translate(hexagon(head_af + 0.8), 0, 8), 5.0)])
    parts = {
        "screw-base": (base, base_det, COL["base"], COL["label"], T_BASE),
        "screw-bolt": (mesh(bolt), None, COL["frame"], None, None),
        "screw-nut": (mesh(nut), None, COL["accent"], None, None),
    }
    scene = [(base, C(COL["base"])), (base_det, C(COL["label"])),
             (tf(mesh(bolt), move=(0, 8, T_BASE - 5)), C(COL["frame"])),
             (tf(mesh(nut), move=(0, 8, T_BASE - 5 + head_h + 46)), C(COL["accent"]))]
    return parts, scene, ["Twist the nut down the bolt: one turn moves it 8 mm.",
                          "A screw is an inclined plane wrapped around a rod."]


# ------------------------------------------------------------------ 5. wheel & axle (windlass)
def wheel_and_axle():
    ax_d, ax_h = 12.0, 70.0                       # axle diameter, axle height above the base top
    cradle = ax_d + 0.8
    post2d, cy = post_profile(ax_h + cradle / 2 + 4, 30, cradle)
    post = flat_piece(post2d, POST_T, 1.0)
    base, base_det = base_plate(130, 120, "WHEEL & AXLE", slots=[(0, -30, 24, POST_T), (0, 30, 24, POST_T)],
                                label_cap=8.0)
    # wheel + axle + drum, printed wheel-down; s = distance along the axle from the wheel's front face
    rim = Point(0, 0).buffer(50, quad_segs=96).difference(Point(0, 0).buffer(43, quad_segs=96))
    spokes = [affinity.rotate(box(-3, 0, 3, 46), 60 * k, origin=(0, 0)) for k in range(6)]
    handles = [affinity.rotate(LineString([(0, 49), (0, 62)]).buffer(4.5, quad_segs=12), 60 * k + 30, origin=(0, 0))
               for k in range(6)]
    wheel2d = unary_union([rim, Point(0, 0).buffer(13, quad_segs=48)] + spokes + handles)
    wa = geom.extrude_rounded(wheel2d, 8, 0, radius=1.6)
    wa = wa + cyl(12, 5, 7.9) + cyl(ax_d / 2, 92 - 8, 8) + cyl(13, 46, 26) + cyl(9, 6, 86)
    wa = wa - cyl(1.8, 30, 0, 0, 0).rotate((0, 90, 0)).translate((-15, 0, 49))     # string hole through the drum
    bucket = cyl(20, 32) - cyl(17.6, 32, 2.4)
    for sgn in (1, -1):
        bucket = bucket - cyl(1.8, 10, 0).rotate((0, 90, 0)).translate((sgn * 15 - 5, 0, 27))
    parts = {
        "windlass-base": (base, base_det, COL["base"], COL["label"], T_BASE),
        "windlass-post-x2": (post, None, COL["frame"], None, None),
        "windlass-wheel-axle": (mesh(wa), None, COL["moving"], None, None),
        "windlass-bucket": (mesh(bucket), None, COL["weight"], None, None),
    }
    z_ax = T_BASE + cy
    wa_s = tf(mesh(wa), ("x", -90), (0, -49, z_ax))          # axle along +Y, wheel at the front
    string = mesh(cyl(0.8, z_ax - 13 - 34 - T_BASE, T_BASE + 34, 13.5, 0))
    scene = [(base, C(COL["base"])), (base_det, C(COL["label"])),
             (flat_to_xz(post, -30), C(COL["frame"])), (flat_to_xz(post, 30), C(COL["frame"])),
             (wa_s, C(COL["moving"])), (string, C("white")),
             (tf(mesh(bucket), move=(13.5, 0, T_BASE + 2)), C(COL["weight"]))]
    return parts, scene, ["Tie string through the hole in the drum and the two holes in the bucket.",
                          "Turn the big wheel: a small push on the rim lifts the bucket."]


# ------------------------------------------------------------------ 6. pulley
def pulley():
    rod_d, ax_h, post_t = 10.0, 150.0, 12.0
    prof, _ = post_profile(ax_h + 22, 30, None)
    prof = prof.difference(Point(0, ax_h).buffer(rod_d / 2 + 0.1, quad_segs=32))   # snug: axle pushes in
    post = flat_piece(prof, post_t, 1.0)
    base, base_det = base_plate(110, 90, "PULLEY", slots=[(0, 14, 24, post_t)])
    hub_r = rod_d / 2 + 0.4                                                      # loose: wheel spins
    prof_w = CrossSection([[(hub_r, -8), (32, -8), (32, -6), (26, 0), (32, 6), (32, 8), (hub_r, 8)]])
    wheel = prof_w.revolve(128).translate((0, 0, 9)) + cyl(10, 1, 16.99) + cyl(10, 1, 0)
    wheel = wheel - cyl(hub_r, 22, -2)
    rod_len = post_t + 20 + 5
    rod = cyl(9, 3) + cyl(rod_d / 2, rod_len, 2.99)
    capm = cyl(9, 4) - cyl(rod_d / 2 + 0.08, 5, -0.5)
    w2 = geom.extrude_rounded(rrect(34, 34, 5), 22, 0, radius=2.0)
    loop2d = Point(0, 0).buffer(9, quad_segs=24).difference(Point(0, 0).buffer(5, quad_segs=24))
    loop2d = unary_union([loop2d.intersection(box(-10, 0, 10, 10)), box(-9, -6, -5, 0.5), box(5, -6, 9, 0.5)])
    loop = geom.extrude(loop2d, 6, -3).rotate((90, 0, 0)).translate((0, 0, 22 + 5))
    wt = w2 + loop
    parts = {
        "pulley-base": (base, base_det, COL["base"], COL["label"], T_BASE),
        "pulley-post": (post, None, COL["frame"], None, None),
        "pulley-wheel": (mesh(wheel), None, COL["moving"], None, None),
        "pulley-axle": (mesh(rod), None, COL["frame"], None, None),
        "pulley-axle-cap": (mesh(capm), None, COL["frame"], None, None),
        "pulley-weight-x2": (mesh(wt), None, COL["weight"], None, None),
    }
    z_ax = T_BASE + ax_h
    y_post_front = 14 - post_t / 2
    scene = [(base, C(COL["base"])), (base_det, C(COL["label"])),
             (flat_to_xz(post, 14), C(COL["frame"])),
             (tf(mesh(rod), ("x", 90), (0, y_post_front + post_t + 3, z_ax)), C(COL["frame"])),
             (tf(mesh(wheel), ("x", 90), (0, y_post_front - 1, z_ax)), C(COL["moving"])),
             (tf(mesh(capm), ("x", 90), (0, y_post_front - 21.5, z_ax)), C(COL["frame"]))]
    yw = y_post_front - 10
    for x, top, col in ((-26, 40, COL["weight"]), (26, 95, COL["accent"])):
        scene.append((mesh(cyl(0.8, z_ax - (T_BASE + top + 31), T_BASE + top + 31, x, yw)), C("white")))
        scene.append((tf(mesh(wt), move=(x, yw, T_BASE + top)), C(col)))
    return parts, scene, ["Push the axle through the hole in the post from the back, slide the wheel on, push the cap on.",
                          "Hang a weight on each end of a string over the wheel and pull one side down."]


MACHINES = {"lever": ("Lever", lever), "inclined-plane": ("Inclined plane", inclined_plane),
            "wedge": ("Wedge", wedge), "screw": ("Screw", screw),
            "wheel-and-axle": ("Wheel & axle", wheel_and_axle), "pulley": ("Pulley", pulley)}
C = printer.color_hex


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", default="", help="Comma list, e.g. screw,pulley")
    p.add_argument("--out", default=None)
    p.add_argument("--no-render", action="store_true")
    a = p.parse_args(argv)
    out = Path(a.out) if a.out else ROOT / "output" / "simple-machines"
    (out / "previews").mkdir(parents=True, exist_ok=True)
    wanted = [k for k in MACHINES if not a.only or k in a.only.split(",")]
    lines = ["# Simple machines (E for Engineering)", "",
             "Six working machines. Everything prints with **no supports** (0.20 mm, 2-3 walls, 15% infill).",
             "Parts with a swap height are two colors: start with the first color, add a color change at that",
             "height (Preview > layer slider > right-click + > Add color change), finish with white.",
             "Uprights push into the slots in their base; add a drop of glue so they stay put.",
             "You'll need string or yarn for the wheel & axle and the pulley.", ""]
    report, pngs = [], []
    for key in wanted:
        title, fn = MACHINES[key]
        parts, scene, tips = fn()
        lines += [f"## {title}", "", "| File | Color | Swap at | Then |", "|---|---|---|---|"]
        for name, (m, d, c1, c2, z) in parts.items():
            pl = [export.Part(name, m, C(c1), f"{c1} PLA")]
            if d is not None:
                pl.append(export.Part(f"{name}-label", d, C(c2), f"{c2} PLA"))
            r = export.save_plate(export.Plate(name, pl), out / key, f"{title}: {name}")
            report.append((name, [round(v) for v in r["size_mm"]], r["not_watertight"]))
            count = name.rsplit("-x", 1)[1] if "-x" in name else "1"
            lines.append(f"| `{key}/{export.slug(name)}.stl` (print {count}) | {c1} | "
                         f"{f'**{z + printer.LAYER:.2f} mm**' if d is not None else 'no swap'} | {c2 or '-'} |")
        lines += [""] + [f"- {t}" for t in tips] + [""]
        if not a.no_render:
            pngs += render.render(scene, out / "previews" / key, views=[("angle", -58, 22)], size=(1000, 900))
    (out / "PRINT_NOTES.md").write_text("\n".join(lines) + "\n")
    if not a.no_render and len(wanted) == len(MACHINES):
        from PIL import Image, ImageChops
        bg = (0xee, 0xf1, 0xf5)
        tiles = []
        for key in wanted:
            im = Image.open(out / "previews" / f"{key}-angle.png").convert("RGB")
            box_ = ImageChops.difference(im, Image.new("RGB", im.size, bg)).convert("L").point(
                lambda v: 255 if v > 12 else 0).getbbox()
            tiles.append(im.crop(box_))
        cw, ch = max(t.width for t in tiles), max(t.height for t in tiles)
        grid = Image.new("RGB", (3 * cw + 4 * 40, 2 * ch + 3 * 40), bg)
        for i, t in enumerate(tiles):
            r, c = divmod(i, 3)
            grid.paste(t, (40 + c * (cw + 40) + (cw - t.width) // 2, 40 + r * (ch + 40) + (ch - t.height)))
        grid.thumbnail((2000, 2000))
        grid.save(out / "lineup.png")
        pngs.append(out / "lineup.png")
    print(json.dumps({"out": str(out), "parts": report, "previews": [str(x) for x in pngs]}, indent=1))


if __name__ == "__main__":
    main()
