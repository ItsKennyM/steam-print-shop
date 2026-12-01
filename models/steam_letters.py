#!/usr/bin/env python3
"""Giant STEAM letters for the lab wall (one print per letter).

Each letter is as big as the P2S bed allows (about 24 cm), in the blocky
Bungee font, with a raised border and its strokes packed with icons for
its subject: S = science, T = technology, E = engineering, A = art,
M = math. Two keyhole slots on the back hang it level on two screws or
nails (or use Command strips on the flat back). Matching word labels
("Science", "Technology", ...) hang underneath.

Each print: base color, then ONE filament swap for the raised border and
icons (no AMS needed). Prints flat, no supports.

  python models/steam_letters.py
  python models/steam_letters.py --letters ST --detail-color black
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import shapely  # noqa: E402
import trimesh  # noqa: E402
from shapely import affinity  # noqa: E402
from shapely.geometry import Point, box  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

from printshop import export, geom, icons, printer, render, text  # noqa: E402

LETTERS = [("S", "Science", "green"), ("T", "Technology", "blue"), ("E", "Engineering", "orange"),
           ("A", "Art", "purple"), ("M", "Math", "red")]
THICK = 10.0            # letter body (mm)
LABEL_THICK = 6.0
DETAIL = 1.2            # raised border + icons
PILLOW = 2.4
MAX_DIM = 240.0         # biggest side of a letter (P2S usable bed ~246)
BORDER_IN, BORDER_W = 4.0, 3.4
ICON_GAP = 3.2
MIN_ICON, MAX_ICON = 24.0, 50.0

# keyhole (mm): screw head up to ~9 mm, shank ~4 mm
KH_HEAD, KH_SHANK, KH_SLIDE = 10.0, 4.6, 12.0
KH_LIP, KH_POCKET = 2.4, 3.0


# ------------------------------------------------------------------ keyholes
def keyhole_footprint(x, y):
    return unary_union([Point(x, y).buffer(KH_HEAD / 2, quad_segs=16),
                        shapely.geometry.LineString([(x, y), (x, y + KH_SLIDE)]).buffer(KH_HEAD / 2)])


def keyhole_cut(x, y):
    """Cavity cut into the BACK (z=0 is the back face, on the build plate)."""
    entry = Point(x, y).buffer(KH_HEAD / 2, quad_segs=16)
    path = shapely.geometry.LineString([(x, y), (x, y + KH_SLIDE)])
    slot = path.buffer(KH_SHANK / 2, quad_segs=12)
    channel = path.buffer(KH_HEAD / 2, quad_segs=12)
    return (geom.extrude(entry, KH_LIP + KH_POCKET, -0.01)
            + geom.extrude(slot, KH_LIP + 0.02, -0.01)
            + geom.extrude(channel, KH_POCKET, KH_LIP))


def find_keyholes(shape, min_sep_frac=0.35, clearance=6.0):
    """Two keyholes at the same height, as high and as far apart as possible."""
    x0, y0, x1, y1 = shape.bounds
    safe = shape.buffer(-clearance)
    for y in np.arange(y1 - KH_SLIDE - KH_HEAD, y0 + (y1 - y0) * 0.35, -2.0):
        xs = [x for x in np.arange(x0, x1, 2.0) if keyhole_footprint(x, y).within(safe)]
        if len(xs) >= 2 and xs[-1] - xs[0] >= min_sep_frac * (x1 - x0):
            return [(xs[0], y), (xs[-1], y)]
    raise ValueError("no room for keyholes")


# ------------------------------------------------------------------ icon fill
def fill_icons(region, names, seed=1, min_size=MIN_ICON, max_size=MAX_ICON, gap=ICON_GAP):
    """Greedy pack: biggest icons where the strokes are widest, cycling subjects."""
    rng = random.Random(seed)
    x0, y0, x1, y1 = region.bounds
    xs, ys = np.meshgrid(np.arange(x0, x1, 2.5), np.arange(y0, y1, 2.5))
    pts = shapely.points(xs.ravel(), ys.ravel())
    inside = shapely.contains(region, pts)
    pts = pts[inside]
    d = shapely.distance(pts, region.boundary)
    order = np.argsort(-d)
    placed, occupied = [], None
    used = {n: 0 for n in names}
    k = 0
    for i in order:
        size = min(max_size, 2 * d[i] * 0.95)
        if size < min_size:
            break
        p = pts[i]
        if occupied is not None and p.distance(occupied) < size * 0.5 + gap:
            continue
        tries = sorted(names, key=lambda n: (used[n], (names.index(n) - k) % len(names)))
        for name in tries:
            g = icons.place(icons.ICONS[name](), size, p.x, p.y, rng.uniform(-14, 14))
            if g.within(region) and (occupied is None or g.distance(occupied) >= gap):
                placed.append(g)
                occupied = g if occupied is None else occupied.union(g.convex_hull)
                used[name] += 1
                k += 1
                break
    return unary_union(placed), len(placed)


# ------------------------------------------------------------------ parts
def letter_shape(ch, font, height):
    g = text.text_geom(ch, font)
    cap = text.cap_height(font)
    g = affinity.scale(g, height / cap, height / cap, origin=(0, 0))
    x0, y0, x1, y1 = g.bounds
    return affinity.translate(g, -(x0 + x1) / 2, -y0)


def build_letter(ch, subject, font, height, seed):
    shape = letter_shape(ch, font, height)
    border = shape.buffer(-BORDER_IN).difference(shape.buffer(-BORDER_IN - BORDER_W))
    region = shape.buffer(-(BORDER_IN + BORDER_W + ICON_GAP))
    icon_g, n = fill_icons(region, icons.SUBJECT_ICONS[subject.lower()], seed=seed)
    details = unary_union([border, icon_g])
    body = geom.extrude_rounded(shape, THICK, 0, radius=PILLOW)
    for x, y in find_keyholes(shape):
        body = body - keyhole_cut(x, y)
    det = geom.extrude_chamfered(details, DETAIL, THICK, chamfer=0.4)
    return shape, geom.manifold_to_mesh(body), geom.heal(geom.manifold_to_mesh(det)), n


def build_label(word, font, max_w=228.0, cap_mm=26.0, pad=11.0):
    g = text.text_geom(word.upper(), font)
    cap = text.cap_height(font)
    s = cap_mm / cap
    w = (g.bounds[2] - g.bounds[0]) * s
    if w > max_w - 2 * pad:
        s *= (max_w - 2 * pad) / w
    g = affinity.scale(g, s, s, origin=(0, 0))
    x0, y0, x1, y1 = g.bounds
    g = affinity.translate(g, -(x0 + x1) / 2, -(y0 + y1) / 2)
    tw, th = x1 - x0, y1 - y0
    plate = box(-tw / 2 - pad, -th / 2 - pad, tw / 2 + pad, th / 2 + pad)
    plate = plate.buffer(-8).buffer(8, quad_segs=16)
    border = plate.buffer(-3).difference(plate.buffer(-5.4))
    body = geom.extrude_rounded(plate, LABEL_THICK, 0, radius=1.6)
    for x in (-tw / 2 - pad + 16, tw / 2 + pad - 16):
        body = body - keyhole_cut(x, -KH_SLIDE / 2)
    det = geom.extrude_chamfered(unary_union([g, border]), DETAIL, LABEL_THICK, chamfer=0.4)
    return plate, geom.manifold_to_mesh(body), geom.manifold_to_mesh(det)


def upright(m, x=0.0, z=0.0):
    """Flat print orientation -> standing up, front facing -Y (for previews)."""
    m = m.copy()
    m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(90), (1, 0, 0)))
    m.apply_translation((x, 0, z))
    return m


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--letters", default="STEAM", help="Which letters to build (default all)")
    p.add_argument("--font", default="bungee")
    p.add_argument("--detail-color", default="white")
    p.add_argument("--no-labels", action="store_true")
    p.add_argument("--out", default=None)
    p.add_argument("--no-render", action="store_true")
    a = p.parse_args(argv)
    out = Path(a.out) if a.out else ROOT / "output" / "steam-letters"
    (out / "previews").mkdir(parents=True, exist_ok=True)
    C = printer.color_hex
    dc = C(a.detail_color)

    # one height for every letter: the biggest where every letter fits the bed
    height = MAX_DIM
    for ch, _, _ in LETTERS:
        g = letter_shape(ch, a.font, 100.0)
        x0, y0, x1, y1 = g.bounds
        height = min(height, MAX_DIM * 100.0 / max(x1 - x0, y1 - y0))

    results, info, scene, x_cursor = [], [], [], 0.0
    gap = 35.0
    for i, (ch, subject, color) in enumerate(LETTERS):
        if ch not in a.letters.upper():
            continue
        shape, body, det, n_icons = build_letter(ch, subject, a.font, height, seed=7 + i)
        lw, lh = shape.bounds[2] - shape.bounds[0], shape.bounds[3] - shape.bounds[1]
        plate = export.Plate(f"letter-{ch}", [
            export.Part(f"{ch}-letter", body, C(color), f"{color} PLA"),
            export.Part(f"{ch}-border-icons", det, dc, f"{a.detail_color} PLA"),
        ])
        if not a.no_render:
            render.render([(body, C(color)), (det, dc)], out / "previews" / f"letter-{ch}",
                          views=[("front", -90, 62)], size=(900, 900))
        x = x_cursor + lw / 2
        x_cursor += lw + gap
        scene += [(upright(body, x, 70), C(color)), (upright(det, x, 70), dc)]
        results.append(export.save_plate(plate, out, f"STEAM letter {ch}"))
        info.append((f"letter-{ch.lower()}", color, THICK, f"{ch} for {subject}: {lw / 10:.1f} x {lh / 10:.1f} cm, "
                                                     f"{n_icons} icons"))
        if not a.no_labels:
            lplate, lbody, ldet = build_label(subject, a.font, max_w=min(228.0, lw + 8))
            lp = export.Plate(f"label-{subject.lower()}", [
                export.Part(f"{subject.lower()}-label", lbody, C(color), f"{color} PLA"),
                export.Part(f"{subject.lower()}-words", ldet, dc, f"{a.detail_color} PLA"),
            ])
            pw = lplate.bounds[2] - lplate.bounds[0]
            scene += [(upright(lbody, x, 25), C(color)), (upright(ldet, x, 25), dc)]
            results.append(export.save_plate(lp, out, f"{subject} label"))
            info.append((f"label-{subject.lower()}", color, LABEL_THICK, f"'{subject.upper()}' label, {pw / 10:.1f} cm wide"))

    pngs = []
    if not a.no_render and scene:
        pngs += render.render(scene, out / "wall", views=[("front", -90, 4), ("angle", -62, 14)], size=(1800, 900))
        # back of the S, to show the keyholes
        first = next(r for r in results if r["plate"].startswith("letter-"))
        back = trimesh.load(first["files"][-1])
        back.apply_transform(trimesh.transformations.rotation_matrix(math.pi, (0, 1, 0)))
        pngs += render.render([(back, C(LETTERS[0][2]))], out / "previews" / "back-keyholes",
                              views=[("back", -90, 62)], size=(900, 900))

    lines = ["# Giant STEAM letters", "",
             f"Each letter is {height / 10:.1f} cm tall (as big as the P2S bed allows), {THICK:.0f} mm thick,",
             "with a raised border and icons for its subject. Labels hang underneath.", "",
             "## Print (one letter or label per print)", "",
             "0.20 mm layers, 2 walls, 10-15% infill, **no supports**. Prints face-up; keyholes are on the bottom.", "",
             "| File | Start with | Swap at | Then | What it is |", "|---|---|---|---|---|"]
    for name, color, z, what in info:
        lines.append(f"| `{name}.stl` | {color} | **{z + printer.LAYER:.2f} mm** | {a.detail_color} | {what} |")
    lines += ["",
              "No AMS: slice, open Preview, drag the layer slider to the swap height, right-click **+**,",
              "*Add color change*. With an AMS: open the `__multicolor.3mf` and pick filaments (answer **Yes** to",
              "'single object with multiple parts'). Any colors work; the defaults are just suggestions.", "",
              "## Hanging", "",
              "Two keyholes on the back of every piece, at exactly the same height, so it hangs level.",
              "Use two screws or nails with heads up to 9 mm wide (like #6 or #8 pan-head screws).",
              "Leave each head sticking out about 3 mm, hook the keyholes over them, and slide the piece down.",
              "On cinder block or if you can't use screws: Command strips on the flat back work too.", "",
              "Suggested layout: letters about 3-4 cm apart, each label centered 2-3 cm under its letter."]
    (out / "PRINT_NOTES.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"out": str(out), "height_mm": round(height, 1),
                      "files": [(r["plate"], [round(v) for v in r["size_mm"]], r["not_watertight"]) for r in results],
                      "previews": [str(x) for x in pngs]}, indent=1))


if __name__ == "__main__":
    main()
