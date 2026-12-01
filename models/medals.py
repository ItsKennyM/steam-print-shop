#!/usr/bin/env python3
"""Challenge medals: flat 7.6 cm medals for STEAM lab competitions.

Gold, silver or bronze disc with a ribbon slot (fits 1-inch / 25 mm
ribbon), a raised rim, the event's icon in the middle, the event name
curved across the top and the place across the bottom. Prints flat,
no supports, ONE filament swap for the raised details.

  python models/medals.py                                   # starter set: 6 events x 1st-3rd
  python models/medals.py --events egg-drop --places 1,2,3,finisher
  python models/medals.py --custom "TOWER BUILD:bridge" --places 1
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
from shapely.geometry import Point, box  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

from printshop import export, geom, icons, printer, render, text  # noqa: E402
from printshop.text import arc_text  # noqa: E402

EVENTS = {
    "paper-plane": ("PAPER PLANES", "paper_plane"),
    "bridge": ("BRIDGE BUILDING", "bridge"),
    "egg-drop": ("EGG DROP", "egg_drop"),
    "robotics": ("ROBOTICS", "robot"),
    "science-fair": ("SCIENCE FAIR", "flask"),
    "coding": ("CODING", "code"),
    "rocket": ("ROCKET LAUNCH", "rocket"),
    "math": ("MATH CHALLENGE", "pi"),
    "art": ("ART CONTEST", "palette"),
    "engineering": ("ENGINEERING", "gear"),
}
PLACES = {"1": ("1ST PLACE", "gold"), "2": ("2ND PLACE", "silver-medal"), "3": ("3RD PLACE", "bronze"),
          "champion": ("CHAMPION", "gold"), "finisher": ("GREAT JOB!", "blue")}
STARTER = ["paper-plane", "bridge", "egg-drop", "robotics", "science-fair", "coding"]

R = 38.0                      # medal radius
T, DETAIL = 4.0, 1.0
TEXT_R = 27.8                 # baseline radius of the curved text
RIBBON_W = 27.0               # slot length (25 mm ribbon + room)


def medal(event_text, icon_name, place_text):
    disc = Point(0, 0).buffer(R, quad_segs=96)
    tab = box(-RIBBON_W / 2 - 5, R - 10, RIBBON_W / 2 + 5, R + 11).buffer(-4).buffer(4, quad_segs=12)
    slot = box(-RIBBON_W / 2, R + 2.2, RIBBON_W / 2, R + 6.8).buffer(-2.2).buffer(2.2, quad_segs=8)
    outline = unary_union([disc, tab]).difference(slot)
    body = geom.extrude_rounded(outline, T, 0, radius=1.0)

    max_arc = 2 * TEXT_R * math.radians(62)          # keep both arcs clear of the side stars
    def fitted(s, cap, top):
        g = text.text_geom(s, "bungee")
        w = (g.bounds[2] - g.bounds[0]) * cap / text.cap_height("bungee")
        return arc_text(s, "bungee", cap * min(1.0, max_arc / w), TEXT_R, top=top)
    rim = Point(0, 0).buffer(R - 1.6, quad_segs=96).difference(Point(0, 0).buffer(R - 3.8, quad_segs=96))
    stars = [icons.place(icons.star(), 6.5, s * TEXT_R, 0.3) for s in (1, -1)]
    det2d = unary_union([rim, icons.place(icons.ICONS[icon_name](), 25, 0, 0.5),
                         fitted(event_text, 5.0, True), fitted(place_text, 5.2, False)] + stars)
    det = geom.extrude_chamfered(det2d.intersection(disc.buffer(-1.2)), DETAIL, T, chamfer=0.25)
    return geom.simplify(geom.manifold_to_mesh(body)), geom.simplify(geom.heal(geom.manifold_to_mesh(det)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--events", default=",".join(STARTER), help=f"Comma list from: {', '.join(EVENTS)}")
    p.add_argument("--custom", action="append", default=[], help='Extra event as "NAME:icon", e.g. "TOWER BUILD:bridge"')
    p.add_argument("--places", default="1,2,3", help=f"Comma list from: {', '.join(PLACES)}")
    p.add_argument("--detail-color", default="black")
    p.add_argument("--out", default=None)
    p.add_argument("--no-render", action="store_true")
    a = p.parse_args(argv)
    out = Path(a.out) if a.out else ROOT / "output" / "medals"
    (out / "medals").mkdir(parents=True, exist_ok=True)
    C = printer.color_hex
    events = [(k, *EVENTS[k]) for k in a.events.split(",") if k]
    for c in a.custom:
        name, icon_name = c.split(":")
        events.append((export.slug(name), name.upper(), icon_name))
    places = a.places.split(",")

    made, by_color, grid_scene = [], {}, []
    for row, pl in enumerate(places):
        place_text, color = PLACES[pl]
        for col, (key, ev_text, icon_name) in enumerate(events):
            body, det = medal(ev_text, icon_name, place_text)
            name = f"{key}-{export.slug(place_text)}"
            parts = [export.Part(name, body, C(color), f"{color} PLA"),
                     export.Part(f"{name}-details", det, C(a.detail_color), f"{a.detail_color} PLA")]
            export.write_3mf(parts, out / "medals" / f"{name}.3mf", f"{ev_text} {place_text}")
            trimesh.util.concatenate([body, det]).export(out / "medals" / f"{name}.stl")
            made.append((name, color, body.is_watertight and det.is_watertight))
            by_color.setdefault(color, []).append((body, det))
            for m, c in ((body, C(color)), (det, C(a.detail_color))):
                mm = m.copy()
                mm.apply_translation((col * 84, -row * 96, 0))
                grid_scene.append((mm, c))

    # one plate per medal color (same swap height, so no AMS needed)
    plates = []
    for color, ms in by_color.items():
        for start in range(0, len(ms), 6):
            chunk = ms[start:start + 6]
            bodies, dets = [], []
            for i, (b, d) in enumerate(chunk):
                dx, dy = (i % 3) * 82, -(i // 3) * 98
                for src, dst in ((b, bodies), (d, dets)):
                    m = src.copy()
                    m.apply_translation((dx, dy, 0))
                    dst.append(m)
            name = f"plate-{color}" + (f"-{start // 6 + 1}" if len(ms) > 6 else "")
            plate = export.Plate(name, [export.Part("medals", trimesh.util.concatenate(bodies), C(color), f"{color} PLA"),
                                        export.Part("details", trimesh.util.concatenate(dets), C(a.detail_color),
                                                    f"{a.detail_color} PLA")])
            export.center_on_bed(plate)
            export.check_fit(plate)
            export.write_3mf(plate.parts, out / f"{name}.3mf", name)
            trimesh.util.concatenate([pt.mesh for pt in plate.parts]).export(out / f"{name}.stl")
            plates.append((name, color, len(chunk)))

    pngs = []
    if not a.no_render:
        pngs += render.render(grid_scene, out / "medals-overview", views=[("top", -90, 72)], size=(1800, 1000))
        b, d = medal(*events[0][1:], PLACES[places[0]][0])
        pngs += render.render([(b, C(PLACES[places[0]][1])), (d, C(a.detail_color))], out / "medal-closeup",
                              views=[("front", -90, 60)], size=(900, 900))

    lines = ["# Challenge medals", "",
             f"{len(made)} medals, 7.6 cm, each prints flat with **no supports** (0.20 mm, 2 walls, 15% infill).",
             f"Start with the medal color and add a color change at **{T + printer.LAYER:.2f} mm** for the raised",
             f"rim, icon and words ({a.detail_color}). The ribbon slot fits 1-inch (25 mm) ribbon.", "",
             "## Ready-made plates (one color each)", "", "| File | Medal color | Medals |", "|---|---|---|"]
    lines += [f"| `{n}.stl` | {c} | {k} |" for n, c, k in plates]
    lines += ["", "Every medal is also on its own in `medals/` as a 3MF (details are a separate part; for one color, give both the same filament).", "",
              "## Make more", "",
              f"Events: {', '.join(EVENTS)}. Places: {', '.join(PLACES)}.",
              '`python models/medals.py --events egg-drop --places 1,2,3,finisher`',
              '`python models/medals.py --custom "TOWER BUILD:bridge" --places 1`']
    (out / "PRINT_NOTES.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"out": str(out), "medals": len(made), "not_watertight": [n for n, _, ok in made if not ok],
                      "plates": plates, "previews": [str(x) for x in pngs]}, indent=1))


if __name__ == "__main__":
    main()
