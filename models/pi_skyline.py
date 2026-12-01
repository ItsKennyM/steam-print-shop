#!/usr/bin/env python3
"""M for Math: the Pi skyline. A night-time city where every building is
the next digit of pi and has exactly that many floors of lit windows.

  pi = 3.14159 26535 89793 23846 26433 ...

Count the floors to read the digits; the digit is also written on the
street under each building. The first tile starts with a little pi
statue and "3."; each tile holds 10 buildings (about 23 cm wide) and the
tiles hang side by side to make one long street.

Each tile prints flat, no supports, with ONE filament swap (navy city,
yellow windows and numbers). Two keyholes on the back hang it level, and
an optional stand holds a tile on a shelf.

  python models/pi_skyline.py              # 3 tiles = pi to 28 decimal places
  python models/pi_skyline.py --tiles 5    # keep going
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import trimesh  # noqa: E402
from manifold3d import Manifold  # noqa: E402
from shapely import affinity  # noqa: E402
from shapely.geometry import LineString, Point, Polygon, box  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

from printshop import export, geom, icons, printer, render, text  # noqa: E402
from printshop.hanging import find_keyholes, keyhole_cut  # noqa: E402

PI = ("3141592653589793238462643383279502884197169399375105820974944592307816406286"
      "208998628034825342117067982148086513282306647093844609550582231725359408128")
SLOTS = 10
BLDG_W, GAP = 21.0, 2.4
PITCH = BLDG_W + GAP
STREET_H = 34.0           # street strip with the digits (bottom 11 mm hides in the shelf stand)
LOBBY_H, FLOOR_H = 15.0, 17.0
THICK, DETAIL = 8.0, 1.2
DIGIT_CAP = 13.0
ROOFS = ["flat", "antenna", "stepped", "peak", "dome", "flat", "stepped", "antenna"]


def word(s, cap, cx, cy, font="bungee", max_w=None):
    g = text.text_geom(s, font)
    k = cap / text.cap_height(font)
    if max_w:
        k = min(k, max_w / (g.bounds[2] - g.bounds[0]))
    g = affinity.scale(g, k, k, origin=(0, 0))
    x0, y0, x1, y1 = g.bounds
    return affinity.translate(g, cx - (x0 + x1) / 2, cy - (y0 + y1) / 2)


def building(x0, digit, roof):
    """One building: lobby + `digit` floors. Returns (body 2D, windows/door 2D)."""
    top = STREET_H + LOBBY_H + digit * FLOOR_H
    x1, cx = x0 + BLDG_W, x0 + BLDG_W / 2
    body = [box(x0, STREET_H - 1, x1, top)]
    if roof == "antenna":
        body += [box(cx - 1.2, top - 0.5, cx + 1.2, top + 13), Point(cx, top + 13).buffer(2.4, quad_segs=12)]
    elif roof == "stepped":
        body += [box(x0 + 4, top - 0.5, x1 - 4, top + 6), box(x0 + 7.5, top + 5.5, x1 - 7.5, top + 10)]
    elif roof == "peak":
        body += [Polygon([(x0 + 1, top - 0.5), (x1 - 1, top - 0.5), (cx, top + 10)])]
    elif roof == "dome":
        body += [Point(cx, top - 0.5).buffer(7.5, quad_segs=24).intersection(box(x0, top - 0.5, x1, top + 9))]
    else:  # flat with a parapet
        body += [box(x0 + 1.5, top - 0.5, x1 - 1.5, top + 2.5)]
    lit = [soft_box(cx - 3.5, STREET_H + 1.5, cx + 3.5, STREET_H + 11.5, 1.2)]          # front door
    for f in range(digit):
        y = STREET_H + LOBBY_H + f * FLOOR_H + 4.5
        lit += [soft_box(cx - 8.0, y, cx - 2.6, y + 8.5, 0.8), soft_box(cx + 2.6, y, cx + 8.0, y + 8.5, 0.8)]
    return unary_union(body), unary_union(lit)


def soft_box(x0, y0, x1, y1, r):
    return box(x0, y0, x1, y1).buffer(-r).buffer(r, quad_segs=6)


def pi_tower(x0):
    """Landmark 'Pi Tower' for the first slot: no window floors (so it isn't read as a digit),
    a big glowing pi on its face instead. Returns (body 2D, lit 2D)."""
    cx, top = x0 + BLDG_W / 2, STREET_H + LOBBY_H + 3.6 * FLOOR_H
    body = unary_union([box(x0, STREET_H - 1, x0 + BLDG_W, top),
                        box(x0 + 3, top - 0.5, x0 + BLDG_W - 3, top + 6),
                        box(cx - 1.2, top + 5.5, cx + 1.2, top + 22), Point(cx, top + 22).buffer(2.6, quad_segs=12)])
    lit = unary_union([icons.place(icons.pi(), 16.5, cx, top - 16),
                       soft_box(cx - 3.5, STREET_H + 1.5, cx + 3.5, STREET_H + 11.5, 1.2),
                       box(x0 + 3, top - 5.5, x0 + BLDG_W - 3, top - 4.3)])
    return body, lit


def tile(index, digits, start_pi):
    """digits: string of up to 10 digits for this tile."""
    bodies, lit = [], []
    street = box(0, 0, SLOTS * PITCH, STREET_H).buffer(-3).buffer(3, quad_segs=8)
    street = unary_union([street, box(0, 6, SLOTS * PITCH, STREET_H)])         # square top corners
    labels = []
    slot = 0
    if start_pi:
        tb, tl = pi_tower(GAP / 2)
        bodies.append(tb)
        lit.append(tl)
        labels.append(unary_union([icons.place(icons.pi(), DIGIT_CAP, GAP / 2 + 5, 21.5),
                                   word("=", DIGIT_CAP * 0.7, GAP / 2 + 15.5, 21.5)]))
        slot = 1
    for k, d in enumerate(digits):
        x0 = GAP / 2 + slot * PITCH
        b, w = building(x0, int(d), ROOFS[(index * SLOTS + slot) % len(ROOFS)])
        bodies.append(b)
        lit.append(w)
        lab = f"{d}." if (start_pi and k == 0) else d
        labels.append(word(lab, DIGIT_CAP, x0 + BLDG_W / 2 + (2.5 if lab.endswith(".") else 0), 21.5,
                           max_w=BLDG_W + 1))
        slot += 1
    shape = unary_union([street] + bodies)
    details = unary_union(lit + labels)
    # a thin lit "curb" line along the street top makes the row read as one street
    details = unary_union([details, box(2, STREET_H - 3.4, SLOTS * PITCH - 2, STREET_H - 2.2)])
    details = details.intersection(shape.buffer(-1.0))
    body = geom.extrude_rounded(shape, THICK, 0, radius=1.0)
    for x, y in find_keyholes(shape, min_sep_frac=0.35, clearance=4.0):
        body = body - keyhole_cut(x, y)
    det = geom.extrude_chamfered(details, DETAIL, THICK, chamfer=0.3)
    return shape, geom.manifold_to_mesh(body), geom.heal(geom.manifold_to_mesh(det))


def shelf_stand(lean=6.0):
    plan = box(-95, -22, 95, 22).buffer(-10).buffer(10, quad_segs=12)
    stand = geom.extrude_rounded(plan, 14.0, 0, radius=2.5)
    slot = Manifold.cube((SLOTS * PITCH + 1.0, THICK + 0.6, 22.0), center=True)
    slot = slot.rotate((-lean, 0, 0)).translate((0, -2, 14.0))
    return geom.manifold_to_mesh(stand - slot)


def upright(m, x=0.0, z=0.0):
    m = m.copy()
    m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(90), (1, 0, 0)))
    m.apply_translation((x, THICK / 2, z))
    return m


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tiles", type=int, default=3)
    p.add_argument("--city-color", default="navy")
    p.add_argument("--light-color", default="yellow")
    p.add_argument("--out", default=None)
    p.add_argument("--no-render", action="store_true")
    a = p.parse_args(argv)
    out = Path(a.out) if a.out else ROOT / "output" / "pi-skyline"
    (out / "previews").mkdir(parents=True, exist_ok=True)
    C = printer.color_hex
    cc, lc = C(a.city_color), C(a.light_color)

    chunks, pos = [], 0
    for i in range(a.tiles):
        n = SLOTS - 1 if i == 0 else SLOTS
        chunks.append(PI[pos:pos + n])
        pos += n
    results, scene, info = [], [], []
    tile_w = SLOTS * PITCH
    for i, digits in enumerate(chunks):
        shape, body, det = tile(i, digits, start_pi=(i == 0))
        x = i * (tile_w + 2)
        scene += [(upright(body, x), cc), (upright(det, x), lc)]
        if not a.no_render and i == 0:
            render.render([(body, cc), (det, lc)], out / "previews" / "tile-1", views=[("front", -90, 70)],
                          size=(1100, 1000))
        plate = export.Plate(f"tile-{i + 1}", [export.Part(f"tile-{i + 1}-city", body, cc, f"{a.city_color} PLA"),
                                               export.Part(f"tile-{i + 1}-lights", det, lc, f"{a.light_color} PLA")])
        results.append(export.save_plate(plate, out, f"Pi skyline tile {i + 1}"))
        first = "3." + digits[1:] if i == 0 else digits
        info.append((f"tile-{i + 1}.stl", first))
    stand = shelf_stand()
    results.append(export.save_plate(export.Plate("shelf-stand", [export.Part("stand", stand, cc,
                                                                              f"{a.city_color} PLA")]), out, "stand"))
    pngs = []
    if not a.no_render:
        pngs += render.render(scene, out / "skyline", views=[("front", -90, 3), ("angle", -70, 12)], size=(2000, 800))
        pngs += render.render([(upright(m, 0, 0), c) for m, c in scene[:2]], out / "previews" / "tile-1-angle",
                              views=[("angle", -60, 15)], size=(1000, 1000))

    shown = "".join(chunks)
    lines = ["# Pi skyline", "",
             "Tile 1 starts with the Pi Tower (the building with the big pi on it); it is not a digit.",
             f"{a.tiles} tiles show pi = {shown[0]}.{shown[1:]} ({len(shown) - 1} decimal places).",
             "Every building has exactly as many floors of lit windows as its digit (a 1 has one floor, a 9 has nine).",
             "The ground-floor lobby with the door does not count.", "",
             "## Print (one tile per print, 0.20 mm, 2 walls, 15% infill, no supports)", "",
             "| File | Start with | Swap at | Then | Digits |", "|---|---|---|---|---|"]
    lines += [f"| `{f}` | {a.city_color} | **{THICK + printer.LAYER:.2f} mm** | {a.light_color} | {d} |" for f, d in info]
    lines += [f"| `shelf-stand.stl` (optional, 1 per tile) | {a.city_color} | no swap | - | - |", "",
              "## Hang it", "",
              "Each tile has two keyholes on the back at the same height. Hang tile 1 first, then each next tile",
              "right beside it with its street lined up, so the streets join into one long road.",
              "Use #6/#8 pan-head screws or nails, heads about 3 mm out. On a shelf, drop a tile into a stand.", "",
              "## Classroom ideas", "",
              "- Count the floors to read pi; check against the numbers on the street.",
              "- Which digit is the tallest building? Which digits show up most?",
              "- March 14 (3/14) is Pi Day: print the next tile and extend the street.",
              f"- `python models/pi_skyline.py --tiles {a.tiles + 2}` makes more tiles (it continues where the last one ended)."]
    (out / "PRINT_NOTES.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"out": str(out), "digits": shown,
                      "files": [(r["plate"], [round(v) for v in r["size_mm"]], r["not_watertight"]) for r in results],
                      "previews": [str(x) for x in pngs]}, indent=1))


if __name__ == "__main__":
    main()
