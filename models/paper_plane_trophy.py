#!/usr/bin/env python3
"""Paper Plane Challenge trophy: a paper airplane flying nose-up at the top
of a curving flight trail, on a two-step base with a plaque.

Four parts, all print with NO supports, glued together:
  plane    classic dart with fold lines; prints wings-down (keel up)
  trail    curving flight path with a dashed line; prints flat, one swap
  base     two-step black base; slot for the trail, recess for the plaque
  plaque   "1ST PLACE / PAPER PLANE CHALLENGE"; prints flat, one swap

1st place is gold and tallest, 2nd silver, 3rd bronze and shortest.

  python models/paper_plane_trophy.py                     # 1st, 2nd and 3rd
  python models/paper_plane_trophy.py --places 1 --year 2027
  python models/paper_plane_trophy.py --event "PAPER AIRPLANE DERBY"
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
from manifold3d import Manifold  # noqa: E402
from shapely import affinity  # noqa: E402
from shapely.geometry import LineString, Polygon, box  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

from printshop import export, geom, printer, render, text  # noqa: E402

PLACES = {1: ("1ST PLACE", "gold", 150.0), 2: ("2ND PLACE", "silver-medal", 132.0), 3: ("3RD PLACE", "bronze", 114.0)}
L, W, K = 150.0, 58.0, 32.0          # plane length, half wingspan, keel depth
WING_T, KEEL_T = 2.4, 6.0
BOSS_X, BOSS_LEN, BOSS_D, BOSS_T = 50.0, 32.0, 26.0, 14.0   # keel mount (center x, length, depth, width)
SLOT_LEN, SLOT_T, SLOT_D = 24.0, 6.0, 13.0
PITCH = 12.0                        # nose-up angle on the trophy
TRAIL_T, TRAIL_W = 6.0, 13.0
BASE_X0 = -24.0                     # where the trail enters the base
DETAIL = 1.0
mesh = geom.manifold_to_mesh


def xz_prism(poly, thickness):
    """2D polygon drawn in (x, z), extruded symmetrically along y."""
    return geom.extrude(poly, thickness, 0).rotate((90, 0, 0)).translate((0, thickness / 2, 0))


def words(s, cap, cx, cy, font="bungee", max_w=None):
    g = text.text_geom(s, font)
    k = cap / text.cap_height(font)
    if max_w:
        k = min(k, max_w / (g.bounds[2] - g.bounds[0]))
    g = affinity.scale(g, k, k, origin=(0, 0))
    x0, y0, x1, y1 = g.bounds
    return affinity.translate(g, cx - (x0 + x1) / 2, cy - (y0 + y1) / 2)


# ------------------------------------------------------------------ plane (display frame: x forward, z up)
def plane():
    wing = Polygon([(L, 0), (4, W), (0, W - 3), (0, -(W - 3)), (4, -W)]).buffer(-1.5).buffer(1.5, quad_segs=8)
    body = geom.extrude_chamfered(wing, WING_T, -WING_T, chamfer=0.4)
    keel = Polygon([(L * 0.9, 0), (10, -K), (0, -K + 6), (0, 0)]).buffer(-1).buffer(1, quad_segs=8)
    body = body + xz_prism(keel, KEEL_T)
    # tapered fairing under the wing that holds the slot: slim at the wing, wider at the bottom
    top_slab = Manifold.cube((BOSS_LEN + 14, KEEL_T, 1.0)).translate((BOSS_X - BOSS_LEN / 2 - 7, -KEEL_T / 2, -1.0))
    bot_slab = Manifold.cube((BOSS_LEN - 4, BOSS_T, 1.0)).translate((BOSS_X - BOSS_LEN / 2 + 2, -BOSS_T / 2, -BOSS_D))
    body = body + Manifold.batch_hull([top_slab, bot_slab])
    slot = Manifold.cube((SLOT_LEN + 0.4, SLOT_T + 0.4, SLOT_D * 2), center=True).translate((BOSS_X, 0, -BOSS_D))
    body = body - slot
    creases = unary_union([LineString([(L - 4, 0), (2, s * W * f)]).buffer(0.55) for s in (1, -1) for f in (0.42, 0.78)])
    body = body - geom.extrude(creases, 1.0, -0.6)        # fold lines on the top of the wings
    return body


def plane_pose(H):
    """Rotation (nose up) + translation that puts the slot's mouth at the trail's mount point."""
    rot = trimesh.transformations.rotation_matrix(math.radians(-PITCH), (0, 1, 0))
    mouth = rot[:3, :3] @ np.array([BOSS_X, 0.0, -BOSS_D])
    down = rot[:3, :3] @ np.array([0.0, 0.0, -1.0])
    along = rot[:3, :3] @ np.array([1.0, 0.0, 0.0])
    mount = np.array([0.0, 0.0, H])
    return rot, mount - mouth, mount, down, along


# ------------------------------------------------------------------ trail (2D in x/z)
def bezier(p0, p1, p2, p3, n=80):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def trail(H):
    _, _, mount, down, along = plane_pose(H)
    m2, d2, a2 = mount[[0, 2]], down[[0, 2]], along[[0, 2]]
    p0 = np.array([BASE_X0, 0.0])
    path = bezier(p0, p0 + [-55, 55], m2 + d2 * 55 - a2 * 40, m2 - d2 * (SLOT_D - 1))
    band = LineString(path).buffer(TRAIL_W / 2, quad_segs=10)
    tab_top = affinity.rotate(box(-SLOT_LEN / 2, -1, SLOT_LEN / 2, SLOT_D - 1),
                              math.degrees(math.atan2(a2[1], a2[0])), origin=(0, 0))
    tab_top = affinity.translate(tab_top, *(m2 - d2 * (SLOT_D - 1)))
    tab_bottom = box(BASE_X0 - 15, -12, BASE_X0 + 15, 1)
    shape = unary_union([band, tab_top, tab_bottom, affinity.translate(band, 0, 0).intersection(box(-999, 0, 999, 9999))])
    shape = shape.difference(box(-999, -99, 999, -12))
    dashes = []
    seg = LineString(path[4:-14])
    d = 0.0
    while d < seg.length - 6:
        dashes.append(LineString([seg.interpolate(d).coords[0], seg.interpolate(min(d + 8, seg.length)).coords[0]]))
        d += 14
    dash2d = unary_union([dsh.buffer(1.6, cap_style="round") for dsh in dashes]).intersection(band.buffer(-2.5))
    return shape, dash2d


# ------------------------------------------------------------------ base + plaque
BASE1 = (130.0, 80.0, 30.0)
BASE2 = (100.0, 58.0, 14.0)
PLAQUE = (104.0, 24.0, 2.4)


def rrect(w, h, r):
    return box(-w / 2, -h / 2, w / 2, h / 2).buffer(-r).buffer(r, quad_segs=12)


def base():
    t1 = geom.extrude_chamfered(rrect(BASE1[0], BASE1[1], 10), BASE1[2], 0, chamfer=1.6)
    t2 = geom.extrude_chamfered(rrect(BASE2[0], BASE2[1], 8), BASE2[2], BASE1[2] - 0.01, chamfer=1.2)
    b = t1 + t2
    top = BASE1[2] + BASE2[2]
    b = b - Manifold.cube((30.6, TRAIL_T + 0.6, 26), center=True).translate((BASE_X0, 0, top))
    pw, ph = PLAQUE[0] + 1.2, PLAQUE[1] + 1.2
    b = b - Manifold.cube((pw, 6, ph), center=True).translate((0, -BASE1[1] / 2 - 3 + PLAQUE[2] + 0.4, BASE1[2] / 2))
    return b


def plaque(place_text, event, year):
    plate = rrect(PLAQUE[0], PLAQUE[1], 3)
    body = geom.extrude_rounded(plate, PLAQUE[2], 0, radius=0.6)
    line2 = f"{event} {year}".strip()
    det2d = unary_union([words(place_text, 8.0, 0, 4.6, max_w=PLAQUE[0] - 14),
                         words(line2, 5.0, 0, -6.2, max_w=PLAQUE[0] - 10),
                         plate.buffer(-1.6).difference(plate.buffer(-2.8))])
    det = geom.extrude_chamfered(det2d, 0.8, PLAQUE[2], chamfer=0.2)
    return body, det


# ------------------------------------------------------------------ assembly + export
def build(place, event, year, out, render_it=True):
    place_text, color, H = PLACES[place]
    C = printer.color_hex
    pc, base_c, trail_c = C(color), C("black"), C("white")
    pl = plane()
    tr_shape, tr_dash = trail(H)
    tr_body = geom.extrude_rounded(tr_shape, TRAIL_T, 0, radius=1.4)
    tr_det = geom.extrude_chamfered(tr_dash, DETAIL, TRAIL_T, chamfer=0.3)
    bs = base()
    pq_body, pq_det = plaque(place_text, event, year)
    top = BASE1[2] + BASE2[2]

    # assembled scene
    rot, move, *_ = plane_pose(H)
    p_asm = mesh(pl)
    p_asm.apply_transform(rot)
    p_asm.apply_translation(move + np.array([0, 0, top]))

    def stand_xz(m, z0):
        m = m.copy()
        m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(90), (1, 0, 0)))
        m.apply_translation((0, TRAIL_T / 2, z0))
        return m

    def plaque_front(m):
        m = m.copy()
        m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(90), (1, 0, 0)))
        m.apply_translation((0, -BASE1[1] / 2 + PLAQUE[2] + 0.4, BASE1[2] / 2))
        return m

    scene = [(mesh(bs), base_c), (stand_xz(mesh(tr_body), top), trail_c), (stand_xz(mesh(tr_det), top), pc),
             (p_asm, pc), (plaque_front(mesh(pq_body)), pc), (plaque_front(mesh(pq_det)), C("black"))]
    tag = f"{place}{['st', 'nd', 'rd'][place - 1]}-place"
    pngs = []
    if render_it:
        pngs += render.render(scene, out / f"trophy-{tag}", views=[("angle", -55, 12), ("side", -90, 4)],
                              size=(1000, 1200))

    # print orientation
    flip = trimesh.transformations.rotation_matrix(math.pi, (1, 0, 0))
    p_print = mesh(pl)
    p_print.apply_transform(flip)
    sub = out / tag
    res = [export.save_plate(export.Plate("plane", [export.Part("plane", p_print, pc, f"{color} PLA")]), sub, "plane"),
           export.save_plate(export.Plate("trail", [export.Part("trail", mesh(tr_body), trail_c, "white PLA"),
                                                     export.Part("trail-dashes", mesh(tr_det), pc, f"{color} PLA")]),
                             sub, "trail"),
           export.save_plate(export.Plate("base", [export.Part("base", mesh(bs), base_c, "black PLA")]), sub, "base"),
           export.save_plate(export.Plate("plaque", [export.Part("plaque", mesh(pq_body), pc, f"{color} PLA"),
                                                      export.Part("plaque-text", mesh(pq_det), C("black"), "black PLA")]),
                             sub, "plaque")]
    return res, pngs, (tag, color, H), scene


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--places", default="1,2,3")
    p.add_argument("--event", default="PAPER PLANE CHALLENGE")
    p.add_argument("--year", default="")
    p.add_argument("--out", default=None)
    p.add_argument("--no-render", action="store_true")
    a = p.parse_args(argv)
    out = Path(a.out) if a.out else ROOT / "output" / "paper-plane-trophy"
    out.mkdir(parents=True, exist_ok=True)
    report, pngs, made, scenes = [], [], [], {}
    for place in [int(x) for x in a.places.split(",")]:
        res, pg, info, scene = build(place, a.event.upper(), a.year, out, not a.no_render)
        scenes[place] = scene
        report += [(info[0], r["plate"], [round(v) for v in r["size_mm"]], r["not_watertight"]) for r in res]
        pngs += pg
        made.append(info)
    if not a.no_render and len(made) > 1:
        # one scene, one camera, so the heights compare honestly: 2nd | 1st | 3rd
        offsets = {2: -170.0, 1: 0.0, 3: 170.0}
        podium = []
        for place, scene in scenes.items():
            for m, c in scene:
                m = m.copy()
                m.apply_translation((offsets.get(place, 0.0), 0, 0))
                podium.append((m, c))
        pngs += render.render(podium, out / "podium", views=[("front", -90, 8)], size=(1800, 1000))
    lines = [f"# {a.event.title()} trophies", "",
             "Each trophy is 4 parts that print with **no supports** (0.20 mm, 2-3 walls, 15% infill), then glue together.", "",
             "| Part | Print it | Color | Swap at | Then |", "|---|---|---|---|---|"]
    for tag, color, H in made:
        lines += [f"| `{tag}/plane.stl` | wings down (as saved) | {color} | no swap | - |",
                  f"| `{tag}/trail.stl` | flat | white | **{TRAIL_T + printer.LAYER:.2f} mm** | {color} |",
                  f"| `{tag}/base.stl` | as saved | black | no swap | - |",
                  f"| `{tag}/plaque.stl` | flat | {color} | **{PLAQUE[2] + printer.LAYER:.2f} mm** | black |"]
    lines += ["", "## Put it together", "",
              "1. Glue the trail's bottom tab into the slot on top of the base (curve toward the back-left).",
              "2. Glue the plaque into the pocket on the front of the base.",
              "3. Glue the plane's keel slot onto the trail's top tab; it sits nose-up.",
              "Super glue (CA) works well. Let the trail set before adding the plane.", "",
              f"1st place is the tallest ({PLACES[1][2] / 10 + (BASE1[2] + BASE2[2]) / 10:.0f}+ cm), then 2nd, then 3rd.",
              "Change the text with `--event \"...\" --year 2027`."]
    (out / "PRINT_NOTES.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"out": str(out), "parts": report, "previews": [str(x) for x in pngs]}, indent=1))


if __name__ == "__main__":
    main()
