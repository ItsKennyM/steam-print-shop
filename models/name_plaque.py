#!/usr/bin/env python3
"""Teacher name plaque + desk stand (two-color, no AMS required).

The plaque prints FLAT (letters facing up) so there are zero overhangs and
no supports. Two colors come from one filament swap at a single layer:
backplate in color A, raised letters in color B. The plaque then slides
into a separate stand that holds it upright, leaning back 10 degrees.

Examples:
  python models/name_plaque.py --name "Ms. Rivera"
  python models/name_plaque.py --name "Mr. Lee" --subtitle "Room 14 • Science" --icon star
  python models/name_plaque.py --name "Sra. Hernández" --font titan --plate-color purple --letter-color yellow
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cadquery as cq  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from shapely import affinity  # noqa: E402
from shapely.geometry import MultiPolygon, Polygon, box  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

from printshop import export, geom, printer, render, text  # noqa: E402


def fill_holes(g):
    polys = [g] if isinstance(g, Polygon) else list(getattr(g, "geoms", []))
    return unary_union([Polygon(p.exterior) for p in polys])


def suggest_split(name: str) -> str:
    """Split at the space or hyphen that best balances the two lines."""
    flat = name.replace("|", " ")
    best, best_i = len(flat), None
    for i, ch in enumerate(flat):
        if ch in " -":
            cut = i + 1
            score = max(len(flat[:cut].strip()), len(flat[cut:].strip()))
            if score < best:
                best, best_i = score, cut
    if best_i is None:
        return flat
    return flat[:best_i].rstrip() + "|" + flat[best_i:].lstrip()


def build(a):
    warnings = []
    cap = text.cap_height(a.font)

    # ---- layout in em units -------------------------------------------
    # "|" in the name splits it into stacked lines: "Mrs.|Washington-Rodriguez"
    rows = [r.strip() for r in a.name.split("|") if r.strip()]
    lh = cap * 1.45
    stacked = []
    for i, r in enumerate(rows):
        g = text.text_geom(r, a.font, tracking=a.tracking)
        gx0, _, gx1, _ = g.bounds
        stacked.append(affinity.translate(g, -(gx0 + gx1) / 2, -i * lh))
    name = unary_union(stacked)
    nx0, ny0, nx1, ny1 = name.bounds
    line = [name]
    icons_em = []
    if a.icon != "none":
        ih = cap * (1.15 if len(rows) == 1 else 1.7)
        ic = geom.ICONS[a.icon]()
        ic = affinity.scale(ic, ih, ih, origin=(0, 0))
        iw = ic.bounds[2] - ic.bounds[0]
        gap = cap * 0.3
        cy = (cap - (len(rows) - 1) * lh) / 2
        sides = ["left", "right"] if a.icon_side == "both" else [a.icon_side]
        for side in sides:
            cx = nx0 - gap - iw / 2 if side == "left" else nx1 + gap + iw / 2
            icons_em.append(affinity.translate(ic, cx, cy))
            line.append(icons_em[-1])
    line_g = unary_union(line)
    lx0, ly0, lx1, ly1 = line_g.bounds

    sub_g = None
    if a.subtitle:
        sub_g = text.text_geom(a.subtitle, a.font)
        sub_g = affinity.scale(sub_g, a.subtitle_ratio, a.subtitle_ratio, origin=(0, 0))

    widest_em = max(lx1 - lx0, (sub_g.bounds[2] - sub_g.bounds[0]) if sub_g else 0)
    max_w = printer.BED[0] - 2 * printer.BED_MARGIN - 6     # ~240 mm on the P2S
    width = a.width
    s = (width - 2 * a.border) / widest_em                   # mm per em
    if cap * s < 15 and width < max_w:                       # long name: use more of the bed
        width = max_w
        s = (width - 2 * a.border) / widest_em
        warnings.append(f"Long name: widened the plaque to {width:.0f} mm.")
    if cap * s > a.max_letter_height:
        s = a.max_letter_height / cap
    if cap * s < 12:
        warnings.append(f"Letters are only {cap * s:.0f} mm tall. Try two lines: --name \"{suggest_split(a.name)}\" "
                        f"or a narrower font like 'lilita'.")

    # ---- scale to mm and center ---------------------------------------
    line_mm = affinity.scale(line_g, s, s, origin=(0, 0))
    line_mm = affinity.translate(line_mm, -(lx0 + lx1) / 2 * s, 0)
    icons_mm = [affinity.translate(affinity.scale(ic, s, s, origin=(0, 0)), -(lx0 + lx1) / 2 * s, 0)
                for ic in icons_em]
    pieces = [line_mm]
    if sub_g is not None:
        sub_mm = affinity.scale(sub_g, s, s, origin=(0, 0))
        sx0, sy0, sx1, sy1 = sub_mm.bounds
        y = line_mm.bounds[1] - a.border * 0.6 - sy1
        name_cx = ((nx0 + nx1) / 2 - (lx0 + lx1) / 2) * s   # center under the name, not the icons
        sub_mm = affinity.translate(sub_mm, name_cx - (sx0 + sx1) / 2, y)
        pieces.append(sub_mm)
        sub_cap = cap * s * a.subtitle_ratio
        if sub_cap < 7:
            warnings.append(f"Subtitle letters are only {sub_cap:.1f} mm tall; consider a shorter subtitle.")
    letters2d = unary_union(pieces)

    thin = letters2d.buffer(-printer.MIN_TEXT_STROKE / 2)
    n_before = len(getattr(letters2d, "geoms", [letters2d]))
    n_after = len(getattr(thin, "geoms", [thin])) if not thin.is_empty else 0
    if n_after < n_before:
        warnings.append("Some letter strokes are thinner than 1.2 mm; use a bolder font or a bigger size.")

    # ---- backplate outline --------------------------------------------
    outline = fill_holes(letters2d.buffer(a.border, quad_segs=24))
    ox0, oy0, ox1, oy1 = outline.bounds
    if a.shape == "bubble":
        body = unary_union([outline, box(ox0, oy0, ox1, (oy0 + line_mm.bounds[1] + line_mm.bounds[3]) / 2 if sub_g is None else line_mm.bounds[1])])
        r = a.border * 0.9
        body = body.buffer(r, quad_segs=24).buffer(-2 * r, quad_segs=24).buffer(r, quad_segs=24)
    else:  # rounded rectangle
        r = a.border * 1.5
        body = box(ox0, oy0, ox1, oy1).buffer(-r).buffer(r, quad_segs=24)
    body = fill_holes(body)
    bx0, by0, bx1, by1 = body.bounds
    y_flat = by0

    # tab that slides into the stand
    flat_w = (bx1 - bx0) - 2 * a.border * 2
    tab_w = max(30.0, flat_w - 16)
    c = 1.0
    tab = Polygon([(-tab_w / 2 + c, y_flat - a.slot_depth), (tab_w / 2 - c, y_flat - a.slot_depth),
                   (tab_w / 2, y_flat - a.slot_depth + c), (tab_w / 2, y_flat + 1),
                   (-tab_w / 2, y_flat + 1), (-tab_w / 2, y_flat - a.slot_depth + c)])
    plate2d = unary_union([body, tab])

    base_t = printer.snap_to_layer(a.plate_thickness)
    letter_h = printer.snap_to_layer(a.letter_height)
    back = geom.extrude_chamfered(plate2d, base_t, 0, chamfer=0.6)
    letters = geom.extrude_chamfered(letters2d, letter_h, base_t, chamfer=0.4)
    back_m = geom.manifold_to_mesh(back)
    letters_m = geom.manifold_to_mesh(letters)

    # optional "pop" tier: a smaller copy of the icon raised on top of it, so a
    # second filament swap gives the icon a colored center with an outline
    pop_m = None
    if a.icon_pop > 0 and icons_mm:
        inner = unary_union([ic.buffer(-a.icon_pop_inset, quad_segs=24) for ic in icons_mm])
        if not inner.is_empty:
            pop = geom.extrude_chamfered(inner, printer.snap_to_layer(a.icon_pop), base_t + letter_h, chamfer=0.4)
            pop_m = geom.manifold_to_mesh(pop)

    # ---- stand ---------------------------------------------------------
    H, D = a.stand_height, a.stand_depth
    L = min(tab_w + 2 * 16, bx1 - bx0)
    slot_w = base_t + 2 * printer.SLIP_FIT
    slot_l = tab_w + 2 * 0.3
    slot_d = a.slot_depth + 1.0
    y_slot = -3.0
    stand = (cq.Workplane("XY").box(L, D, H, centered=(True, True, False))
             .edges("|Z").fillet(min(8, D / 2 - 1)).faces(">Z").edges().fillet(3))
    slot = (cq.Workplane("XY").box(slot_l, slot_w, 2 * slot_d, centered=True)
            .rotate((0, 0, 0), (1, 0, 0), -a.lean).translate((0, y_slot, H)))
    stand = stand.cut(slot)
    stand_m = geom.cq_to_mesh(stand, tol=0.02)

    # ---- assembled preview transform (print coords -> standing) -------
    def standing(m: trimesh.Trimesh) -> trimesh.Trimesh:
        m = m.copy()
        m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(90), (1, 0, 0)))
        m.apply_translation((0, base_t / 2, -y_flat))
        m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(-a.lean), (1, 0, 0)))
        m.apply_translation((0, y_slot, H))
        return m

    info = {
        "plaque_mm": (bx1 - bx0, by1 - (y_flat - a.slot_depth), base_t + letter_h),
        "letter_cap_mm": cap * s,
        "color_change_z": base_t,
        "second_change_z": base_t + letter_h if pop_m is not None else None,
        "stand_mm": (L, D, H),
        "warnings": warnings,
    }
    return back_m, letters_m, pop_m, stand_m, standing, info


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help='Text on the plaque, e.g. "Ms. Rivera"')
    p.add_argument("--subtitle", default="", help='Optional smaller second line, e.g. "Room 12"')
    p.add_argument("--font", default="lilita", help=f"One of {list(text.FONTS)} or a .ttf path")
    p.add_argument("--icon", default="none", choices=["none", *geom.ICONS])
    p.add_argument("--icon-side", default="left", choices=["left", "right", "both"])
    p.add_argument("--icon-pop", type=float, default=0,
                   help="Raise the icon's center this many mm above the letters (e.g. 1.2) for a 3rd color / outlined look")
    p.add_argument("--icon-pop-inset", type=float, default=2.0, help="Width of the icon outline, mm")
    p.add_argument("--icon-pop-color", default=None, help="Color of the icon center (defaults to plate color)")
    p.add_argument("--shape", default="bubble", choices=["bubble", "rounded"])
    p.add_argument("--width", type=float, default=200, help="Plaque width in mm (max ~240 on the P2S)")
    p.add_argument("--max-letter-height", type=float, default=42, help="Cap height limit, mm")
    p.add_argument("--border", type=float, default=6, help="Backplate margin around letters, mm")
    p.add_argument("--plate-thickness", type=float, default=4.0)
    p.add_argument("--letter-height", type=float, default=2.4, help="How far letters stick up, mm")
    p.add_argument("--tracking", type=float, default=0.0, help="Extra letter spacing in em (e.g. 0.03)")
    p.add_argument("--subtitle-ratio", type=float, default=0.42)
    p.add_argument("--slot-depth", type=float, default=10)
    p.add_argument("--stand-height", type=float, default=15)
    p.add_argument("--stand-depth", type=float, default=40)
    p.add_argument("--lean", type=float, default=10, help="Degrees the plaque leans back")
    p.add_argument("--plate-color", default="blue")
    p.add_argument("--letter-color", default="white")
    p.add_argument("--stand-color", default=None, help="Defaults to plate color")
    p.add_argument("--out", default=None, help="Output folder (default output/<name>-name-plaque)")
    p.add_argument("--no-render", action="store_true")
    a = p.parse_args(argv)

    plate_c = printer.color_hex(a.plate_color)
    letter_c = printer.color_hex(a.letter_color)
    stand_c = printer.color_hex(a.stand_color or a.plate_color)
    out = Path(a.out) if a.out else ROOT / "output" / f"{export.slug(a.name)}-name-plaque"

    back_m, letters_m, pop_m, stand_m, standing, info = build(a)
    pop_name = a.icon_pop_color or a.plate_color
    pop_c = printer.color_hex(pop_name)

    plaque = export.Plate("plaque", [
        export.Part("backplate", back_m, plate_c, f"{a.plate_color} PLA"),
        export.Part("letters", letters_m, letter_c, f"{a.letter_color} PLA"),
    ])
    if pop_m is not None:
        plaque.parts.append(export.Part(f"{a.icon}-center", pop_m, pop_c, f"{pop_name} PLA"))
    stand = export.Plate("stand", [export.Part("stand", stand_m, stand_c, f"{(a.stand_color or a.plate_color)} PLA")])

    # preview (assembled, standing up) before files are re-centered
    pngs = []
    if not a.no_render:
        pngs = render.render(
            [(standing(back_m), plate_c), (standing(letters_m), letter_c), (stand_m, stand_c)]
            + ([(standing(pop_m), pop_c)] if pop_m is not None else []),
            out / "preview", views=[("front", -72, 14), ("angle", -40, 22)])
        # how it sits on the build plate (letters up)
        pngs += render.render([(p.mesh, p.color) for p in plaque.parts], out / "plate",
                              views=[("bed", -75, 50)], size=(1400, 900))

    results = [export.save_plate(plaque, out, a.name), export.save_plate(stand, out, a.name)]
    cz = info["color_change_z"]
    z2 = info["second_change_z"]
    if z2 is None:
        swap_text = (f"**No AMS (one manual swap):** open `plaque.stl`. Slice, go to Preview, drag the\n"
                     f"layer slider to **{cz + printer.LAYER:.2f} mm** (the first layer of the letters), right-click\n"
                     f"the **+** and pick *Add color change*. Start with {a.plate_color}; the P2S pauses\n"
                     f"at that layer and you load {a.letter_color}.")
        part_list = "`backplate` and `letters`"
    else:
        swap_text = (f"**No AMS (two manual swaps):** open `plaque.stl`, slice, and go to Preview.\n"
                     f"Drag the layer slider to **{cz + printer.LAYER:.2f} mm**, right-click the **+**, *Add color change*.\n"
                     f"Then drag to **{z2 + printer.LAYER:.2f} mm** and add a second color change.\n"
                     f"Start with {a.plate_color}. At the first pause load {a.letter_color} (letters + {a.icon} outline);\n"
                     f"at the second pause load {pop_name} (center of the {a.icon}).\n"
                     f"Only want one swap? Skip the second one; the {a.icon} just comes out all {a.letter_color}.")
        part_list = f"`backplate`, `letters` and `{a.icon}-center`"
    notes = f"""# Name plaque: {a.name}

Font: {a.font} · Letters about {info['letter_cap_mm']:.0f} mm tall
Plaque: {info['plaque_mm'][0]:.0f} x {info['plaque_mm'][1]:.0f} mm · Stand: {info['stand_mm'][0]:.0f} x {info['stand_mm'][1]:.0f} x {info['stand_mm'][2]:.0f} mm

## Print 1: plaque (prints flat, letters up, no supports)
{swap_text}

**With AMS:** open `plaque__multicolor.3mf`. Answer **Yes** to "load as a single
object with multiple parts". Then set the filament for {part_list}.

Settings: 0.20 mm Standard, 2 walls, 15% infill, no supports. Textured PEI plate works well.
Optional: turn on *Ironing* (top surfaces only) for super-smooth letter tops.

## Print 2: stand
Open `stand.stl` and print as-is (slot facing up). 0.20 mm, 15% infill, no supports.

## Assemble
Slide the plaque's bottom tab into the slot, letters facing forward. It leans back {a.lean:.0f} degrees.
If the fit is too tight, sand the tab lightly. If it's loose, add a drop of glue or a strip of tape.
"""
    if info["warnings"]:
        notes += "\n## Warnings\n" + "\n".join(f"- {w}" for w in info["warnings"]) + "\n"
    (out / "PRINT_NOTES.md").write_text(notes)

    print(json.dumps({"out": str(out), "plates": results, "previews": [str(x) for x in pngs],
                      **{k: v for k, v in info.items()}}, indent=2))


if __name__ == "__main__":
    main()
