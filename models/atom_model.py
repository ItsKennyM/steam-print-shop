#!/usr/bin/env python3
"""Bohr-model atom board for the lab wall or a shelf (default: carbon).

A round "space" board (about 23 cm) with raised electron shells and the
element's name curved around the edge. Protons, neutrons and electrons are
separate push-on pieces in their own colors, so they print in true colors
with no AMS, and the board can be rebuilt for other elements:

  board        navy, one swap to white (shells + text)       keyholes + shelf tab
  protons      red "gumdrops" with a raised white  +
  neutrons     gray gumdrops (neutral, no sign)
  electrons    smaller yellow gumdrops with a raised black  -
  stand        optional shelf stand (board leans back 10 degrees)

  python models/atom_model.py                # carbon
  python models/atom_model.py --element O    # any element from H (1) to Ar (18)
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
import shapely  # noqa: E402
import trimesh  # noqa: E402
from manifold3d import Manifold  # noqa: E402
from shapely import affinity  # noqa: E402
from shapely.geometry import Point, box  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

from printshop import export, geom, printer, render, text  # noqa: E402
from printshop.hanging import find_keyholes, keyhole_cut  # noqa: E402

# Z, symbol, name, neutrons (most common isotope)
ELEMENTS = [
    (1, "H", "Hydrogen", 0), (2, "He", "Helium", 2), (3, "Li", "Lithium", 4), (4, "Be", "Beryllium", 5),
    (5, "B", "Boron", 6), (6, "C", "Carbon", 6), (7, "N", "Nitrogen", 7), (8, "O", "Oxygen", 8),
    (9, "F", "Fluorine", 10), (10, "Ne", "Neon", 10), (11, "Na", "Sodium", 12), (12, "Mg", "Magnesium", 12),
    (13, "Al", "Aluminum", 14), (14, "Si", "Silicon", 14), (15, "P", "Phosphorus", 16), (16, "S", "Sulfur", 16),
    (17, "Cl", "Chlorine", 18), (18, "Ar", "Argon", 22),
]
SHELL_CAP = [2, 8, 8]

BOARD_R = 115.0
BOARD_T = 8.0
DETAIL = 1.2
RING_W = 3.2
TEXT_R = 104.5             # baseline radius for the curved text (outside every shell)
RIM = (111.6, 113.6)       # thin raised rim at the edge
TAB_W, TAB_H = 80.0, 12.0   # bottom tab that drops into the shelf stand
PEG_CLEAR = 0.3

# particle "gumdrops": diameter, height, top rounding, peg diameter, peg height
NUC = dict(d=16.0, h=7.0, r=3.4, peg_d=5.0, peg_h=4.5)
ELEC = dict(d=13.0, h=6.0, r=2.8, peg_d=4.0, peg_h=4.0)


# ------------------------------------------------------------------ layout
def nucleus_layout(n, spacing):
    """Concentric rings of particles: tries every inner-ring size, keeps the smallest cluster."""
    best = None
    for k1 in range(1, min(n, 7) + 1):
        rings, radii, rem = [k1], [0.0 if k1 == 1 else spacing / (2 * math.sin(math.pi / k1))], n - k1
        while rem > 0:
            rn = radii[-1] + spacing * 0.9 if radii[-1] > 0 else spacing
            cap = max(1, int(2 * math.pi * rn / spacing))
            k = min(rem, cap)
            rings.append(k)
            radii.append(rn)
            rem -= k
        if best is None or radii[-1] < best[0] - 1e-6:
            best = (radii[-1], rings, radii)
    pts = []
    for i, (k, r) in enumerate(zip(best[1], best[2])):
        off = math.pi / 2 + i * math.pi / max(k, 1)
        pts += [(r * math.cos(off + 2 * math.pi * j / k), r * math.sin(off + 2 * math.pi * j / k)) for j in range(k)]
    return pts, best[0]


def assign_types(n, protons):
    """Spread protons evenly through the cluster (Bresenham style)."""
    return ["p" if (i + 1) * protons // n > i * protons // n else "n" for i in range(n)]


def shells_for(z):
    out, left = [], z
    for cap in SHELL_CAP:
        if left <= 0:
            break
        out.append(min(cap, left))
        left -= cap
    return out


def nucleon_size(nucleons, n_shells):
    """Biggest proton/neutron size (16 mm max) that still leaves room for the shells."""
    for d in (16, 15, 14, 13, 12, 11, 10):
        _, rad = nucleus_layout(nucleons, d + 0.8)
        r_in = rad + d / 2 + ELEC["d"] / 2 + 9
        r_out = TEXT_R - 5 - ELEC["d"] / 2 - 1.5
        if n_shells == 1 or (r_out - r_in) / (n_shells - 1) >= ELEC["d"] + 4:
            break
    k = d / NUC["d"]
    return dict(d=d, h=NUC["h"] * k, r=NUC["r"] * k, peg_d=max(3.6, NUC["peg_d"] * k), peg_h=NUC["peg_h"] * min(1, k + 0.1))


def electron_offset(k):
    """Rotate a shell's electrons so none sits under the curved text (top and bottom)."""
    best = (-1, 0.0)
    for deg in range(0, 360 // k + 1):
        angs = [(deg + 360 * j / k) % 360 for j in range(k)]
        clear = min(min(abs(a - 90), abs(a - 270), 360 - abs(a - 90), 360 - abs(a - 270)) for a in angs)
        if clear > best[0] + 1e-9:
            best = (clear, math.radians(deg))
    return best[1]


# ------------------------------------------------------------------ curved text
def arc_text(s, font, cap_mm, radius, top=True):
    """Text bent around a circle. Top arc reads left-to-right with letters
    pointing outward; bottom arc reads left-to-right with letters pointing in."""
    g = text.text_geom(s, font)
    k = cap_mm / text.cap_height(font)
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


# ------------------------------------------------------------------ parts
def gumdrop(p, symbol=None):
    """Push-on particle (flat side down, peg socket underneath) + optional raised sign."""
    body = geom.extrude_rounded(Point(0, 0).buffer(p["d"] / 2, quad_segs=32), p["h"], 0, radius=p["r"])
    sock = Point(0, 0).buffer(p["peg_d"] / 2 + PEG_CLEAR, quad_segs=16)
    body = body - geom.extrude(sock, p["peg_h"] + 0.5, -0.01)
    det = None
    if symbol:
        top = p["d"] / 2 - p["r"]
        bar = box(-top * 0.8, -0.9, top * 0.8, 0.9)
        sign = unary_union([bar, affinity.rotate(bar, 90, origin=(0, 0))]) if symbol == "+" else bar
        det = geom.manifold_to_mesh(geom.extrude_chamfered(sign, DETAIL, p["h"], chamfer=0.2))
    return geom.manifold_to_mesh(body), det


def build_board(el, font_title, font_small):
    z, sym, name, neutrons = el
    shells = shells_for(z)
    disc = Point(0, 0).buffer(BOARD_R, quad_segs=96)
    tab = box(-TAB_W / 2, -BOARD_R - TAB_H, TAB_W / 2, -BOARD_R + 5).buffer(-3).buffer(3)
    outline = unary_union([disc, tab])

    nucleons = z + neutrons
    nuc = nucleon_size(nucleons, len(shells))
    nuc_pts, nuc_r = nucleus_layout(nucleons, nuc["d"] + 0.8)
    types = assign_types(nucleons, z)

    r_out = TEXT_R - 5 - ELEC["d"] / 2 - 1.5
    r_in = nuc_r + nuc["d"] / 2 + ELEC["d"] / 2 + 9
    if len(shells) == 1:
        radii = [max(r_in, (r_in + r_out) / 2 - 10)]
    else:
        radii = list(np.linspace(r_in, r_out, len(shells)))
    elec_pts = []
    for k, r in zip(shells, radii):
        off = electron_offset(k)
        elec_pts += [(r * math.cos(off + 2 * math.pi * j / k), r * math.sin(off + 2 * math.pi * j / k)) for j in range(k)]

    rings = unary_union([Point(0, 0).buffer(r + RING_W / 2, quad_segs=96).difference(
        Point(0, 0).buffer(r - RING_W / 2, quad_segs=96)) for r in radii])
    edge = Point(0, 0).buffer(RIM[1], quad_segs=96).difference(Point(0, 0).buffer(RIM[0], quad_segs=96))
    title = arc_text(f"{name.upper()} ({sym})", font_title, 9.5, TEXT_R, top=True)
    counts = f"{z} PROTON{'S' * (z != 1)} • {neutrons} NEUTRON{'S' * (neutrons != 1)} • {z} ELECTRON{'S' * (z != 1)}"
    try:
        sub = arc_text(counts, font_small, 6.2, TEXT_R, top=False)
    except ValueError:
        sub = arc_text(counts.replace("•", "·"), font_small, 6.2, TEXT_R, top=False)
    details = unary_union([rings, edge, title, sub])

    body = geom.extrude_rounded(outline, BOARD_T, 0, radius=2.0)
    # keyholes on the back, clear of the tab
    for x, y in find_keyholes(disc, min_sep_frac=0.35, clearance=12):
        body = body - keyhole_cut(x, y)
    det = geom.extrude_chamfered(details, DETAIL, BOARD_T, chamfer=0.4)
    for (x, y) in nuc_pts:
        peg = geom.extrude_chamfered(Point(x, y).buffer(nuc["peg_d"] / 2, quad_segs=16), nuc["peg_h"] + 0.3,
                                     BOARD_T - 0.3, chamfer=0.6)
        det = det + peg
    for (x, y) in elec_pts:
        peg = geom.extrude_chamfered(Point(x, y).buffer(ELEC["peg_d"] / 2, quad_segs=16), ELEC["peg_h"] + 0.3,
                                     BOARD_T - 0.3, chamfer=0.6)
        det = det + peg
    layout = dict(nucleus=list(zip(nuc_pts, types)), electrons=elec_pts, shells=shells, radii=radii, nuc=nuc)
    return outline, geom.manifold_to_mesh(body), geom.heal(geom.manifold_to_mesh(det)), layout


def build_stand(lean=10.0):
    plan = box(-62, -32, 62, 32).buffer(-12).buffer(12, quad_segs=16)
    stand = geom.extrude_rounded(plan, 16.0, 0, radius=3.0)
    slot = Manifold.cube((TAB_W + 0.8, BOARD_T + 0.6, 2 * (TAB_H + 2)), center=True)
    slot = slot.rotate((-lean, 0, 0)).translate((0, -4, 16.0))
    return geom.manifold_to_mesh(stand - slot)


def grid(meshes_list, gap=4.0, cols=None):
    """Lay identical small pieces out in a grid (each entry = list of meshes for one piece)."""
    n = len(meshes_list)
    cols = cols or math.ceil(math.sqrt(n))
    out = []
    for i, ms in enumerate(meshes_list):
        v = np.vstack([m.vertices for m in ms])
        w = (v.max(0) - v.min(0))[0]
        r, c = divmod(i, cols)
        placed = []
        for m in ms:
            m = m.copy()
            m.apply_translation((c * (w + gap), -r * (w + gap), 0))
            placed.append(m)
        out.append(placed)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--element", default="C", help="Symbol or atomic number, H (1) to Ar (18)")
    p.add_argument("--extra", type=int, default=2, help="Spare particles of each kind")
    p.add_argument("--out", default=None)
    p.add_argument("--no-render", action="store_true")
    a = p.parse_args(argv)
    key = a.element.strip()
    el = next((e for e in ELEMENTS if e[1].lower() == key.lower() or str(e[0]) == key), None)
    if el is None:
        raise SystemExit(f"Unknown element {key!r}; choose H (1) to Ar (18)")
    z, sym, name, neutrons = el
    out = Path(a.out) if a.out else ROOT / "output" / f"atom-{name.lower()}"
    (out / "previews").mkdir(parents=True, exist_ok=True)
    C = printer.color_hex
    col = dict(board="navy", lines="white", proton="red", neutron="gray", electron="yellow", sign_p="white",
               sign_e="black", stand="navy")

    outline, board, det, layout = build_board(el, "fredoka", "fredoka")  # keeps symbol case (Ar, not AR)
    pro = gumdrop(layout["nuc"], "+")
    neu = gumdrop(layout["nuc"])
    ele = gumdrop(ELEC, "-")
    stand = build_stand()

    # ---------------- previews (assembled)
    def at(ms, x, y, z0):
        res = []
        for m in ms:
            if m is None:
                continue
            m = m.copy()
            m.apply_translation((x, y, z0))
            res.append(m)
        return res

    flat = [(board, C(col["board"])), (det, C(col["lines"]))]
    z0 = BOARD_T + 0.3
    for (x, y), t in layout["nucleus"]:
        b, d = pro if t == "p" else neu
        for m, c in zip(at([b, d], x, y, z0), (C(col["proton"] if t == "p" else col["neutron"]), C(col["sign_p"]))):
            flat.append((m, c))
    for (x, y) in layout["electrons"]:
        for m, c in zip(at(list(ele), x, y, z0), (C(col["electron"]), C(col["sign_e"]))):
            flat.append((m, c))

    def stood(m):
        m = m.copy()
        m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(90), (1, 0, 0)))
        m.apply_translation((0, BOARD_T / 2, BOARD_R + TAB_H - 13))
        m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(-10), (1, 0, 0)))
        m.apply_translation((0, -4, 16.0))
        return m

    pngs = []
    if not a.no_render:
        pngs += render.render(flat, out / "previews" / "board", views=[("front", -90, 70)], size=(1100, 1100))
        pngs += render.render([(stood(m), c) for m, c in flat] + [(stand, C(col["stand"]))], out / "shelf",
                              views=[("angle", -60, 14), ("front", -90, 6)], size=(1300, 1200))

    # ---------------- files
    results, info = [], []
    bp = export.Plate("board", [export.Part("board", board, C(col["board"]), f"{col['board']} PLA"),
                                export.Part("shells-text-pegs", det, C(col["lines"]), f"{col['lines']} PLA")])
    if not a.no_render:
        pngs += render.render([(pt.mesh, pt.color) for pt in bp.parts], out / "previews" / "plate-board",
                              views=[("bed", -90, 62)], size=(900, 900))
    results.append(export.save_plate(bp, out, f"{name} atom"))
    info.append(("board.stl", col["board"], f"{BOARD_T + printer.LAYER:.2f} mm", col["lines"],
                 f"Board, {2 * BOARD_R / 10:.0f} cm round"))

    n_p, n_n, n_e = z + a.extra, neutrons + (a.extra if neutrons else 0), z + a.extra
    for label, piece, count, c1, c2, hgt in (("protons", pro, n_p, col["proton"], col["sign_p"], layout["nuc"]["h"]),
                                             ("neutrons", neu, n_n, col["neutron"], None, None),
                                             ("electrons", ele, n_e, col["electron"], col["sign_e"], ELEC["h"])):
        if count == 0:
            continue
        laid = grid([[m for m in piece if m is not None] for _ in range(count)])
        parts = [export.Part(label, trimesh.util.concatenate([ms[0] for ms in laid]), C(c1), f"{c1} PLA")]
        if c2:
            parts.append(export.Part(f"{label}-signs", trimesh.util.concatenate([ms[1] for ms in laid]), C(c2),
                                     f"{c2} PLA"))
        results.append(export.save_plate(export.Plate(label, parts), out, f"{name} atom"))
        info.append((f"{label}.stl", c1, f"{hgt + printer.LAYER:.2f} mm" if c2 else "no swap", c2 or "-",
                     f"{count} {label} ({count - (z if label != 'neutrons' else neutrons)} spare)"))
    results.append(export.save_plate(export.Plate("shelf-stand", [export.Part("stand", stand, C(col["stand"]),
                                                                              f"{col['stand']} PLA")]), out, "stand"))
    info.append(("shelf-stand.stl", col["stand"], "no swap", "-", "Optional shelf stand"))

    lines = [f"# {name} atom (Bohr model)", "",
             f"{z} protons, {neutrons} neutrons, {z} electrons. Shells: {' + '.join(map(str, layout['shells']))} electrons.", "",
             "## Print (0.20 mm, 2 walls, 15% infill, no supports)", "",
             "| File | Start with | Swap at | Then | What it is |", "|---|---|---|---|---|"]
    lines += [f"| `{f}` | {c1} | **{zs}** | {c2} | {w} |" for f, c1, zs, c2, w in info]
    lines += ["",
              "No AMS: slice, open Preview, drag the layer slider to the swap height, right-click **+**,",
              "*Add color change*. With an AMS: open the `__multicolor.3mf` instead. Colors are only suggestions.", "",
              "## Build it", "",
              "Push the particles onto the pegs: protons (red, +) and neutrons (gray) fill the nucleus in the middle,",
              "electrons (yellow, -) sit on the shell rings. Mix protons and neutrons so the nucleus looks",
              "speckled, like the preview. For a permanent wall piece, add a dot of glue under each particle.", "",
              "**Wall:** two keyholes on the back (same height) for #6/#8 pan-head screws or nails, heads 3 mm out.",
              "**Shelf:** drop the bottom tab into the shelf stand.", "",
              "**Other elements:** the particles pull off, so students can rebuild the board.",
              "`python models/atom_model.py --element O` makes a matching board for any element from H to Ar.", "",
              f"Note: the particles are small ({layout['nuc']['d']:.0f} mm). Keep them away from young children, or glue them on."]
    (out / "PRINT_NOTES.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"out": str(out), "element": name, "shells": layout["shells"], "radii": [round(r) for r in layout["radii"]],
                      "files": [(r["plate"], [round(v) for v in r["size_mm"]], r["not_watertight"]) for r in results],
                      "previews": [str(x) for x in pngs]}, indent=1))


if __name__ == "__main__":
    main()
