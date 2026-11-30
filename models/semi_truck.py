#!/usr/bin/env python3
"""Long-nose semi truck + 53' dry-van trailer (about 1:75 scale, ~29 cm long).

Designed so it prints on the P2S with NO supports and NO AMS required:

  Plate 1 "tractor-and-wheels": the cab/chassis prints upright on its flat
          bottom; 10 wheels print flat with axle pins pointing up. All black.
          (AMS optional: silver hubcaps.)
  Plate 2 "trailer": prints UPSIDE DOWN (roof on the bed). White box first,
          one filament swap, then the black undercarriage on top.

Wheels push into holes (add a drop of glue for display). The trailer's
kingpin drops into the fifth-wheel slot, so it hooks and unhooks for real.

Examples:
  python models/semi_truck.py
  python models/semi_truck.py --cab-color red --trailer-color white
  python models/semi_truck.py --side-text "WORLD'S BEST DAD"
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

from printshop import export, geom, printer, render, text  # noqa: E402

# ---------------- key dimensions (mm, display coords: ground z=0, +X forward)
R = 7.0                 # wheel radius
AXLE_Z = 7.0
FRONT_W, DUAL_W = 5.5, 8.5
PIN_D, HOLE_D = 3.0, 3.0 + printer.PIN_HOLE_EXTRA
HOLE_DEPTH = 6.5
TRACTOR_FLOOR = 4.0     # tractor's flat bottom (becomes the bed)
FW_X = 19.0             # fifth-wheel / kingpin X position
FW_TOP = 16.5           # fifth-wheel plate top = trailer rail bottom
KINGPIN_FROM_FRONT = 12.5
TRAILER_L, TRAILER_HALF_W = 210.0, 17.0
TRAILER_FLOOR, TRAILER_TOP = 19.0, 59.0
FRONT_AXLE_X = 100.0
REAR_AXLES_X = (10.0, 26.0)
TRAILER_AXLES_X = (-168.0, -184.0)   # trailer-local (front of trailer = 0)


# ---------------- CadQuery helpers
def box(x0, x1, y0, y1, z0, z1):
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    z0, z1 = sorted((z0, z1))
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False).translate((x0, y0, z0))


def cyl(axis, c, r, a0, a1):
    p = {"x": (a0, c[0], c[1]), "y": (c[0], a0, c[1]), "z": (c[0], c[1], a0)}[axis]
    d = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[axis]
    return cq.Workplane("XY").add(cq.Solid.makeCylinder(r, a1 - a0, cq.Vector(*p), cq.Vector(*d)))


def prism_xz(pts, y0, y1):
    """Polygon in the side view (x, z), extruded across the truck from y0 to y1."""
    return cq.Workplane("XZ").polyline(pts).close().extrude(y1 - y0).translate((0, y1, 0))


def both_sides(wp):
    return wp.union(wp.mirror("XZ"))


def try_fillet(wp, sel, r):
    try:
        return wp.edges(sel).fillet(r)
    except Exception:
        try:
            return wp.edges(sel).fillet(r * 0.5)
        except Exception:
            return wp


def zbox(z0, z1=999):
    return cq.selectors.BoxSelector((-999, -999, z0), (999, 999, z1))


def union_all(parts):
    out = parts[0]
    for p in parts[1:]:
        out = out.union(p)
    return out


# ---------------- TRACTOR
def build_tractor():
    parts = []
    # rear chassis / deck that carries the drive axles
    parts.append(box(0, 42, -8.2, 8.2, TRACTOR_FLOOR, 12))
    # mudflaps behind drive wheels
    parts.append(both_sides(box(-0.6, 0.8, 4.0, 16.8, TRACTOR_FLOOR, 14)))
    parts.append(both_sides(box(-0.6, 2.4, 4.0, 16.8, 12.4, 14)))      # mudflap hanger
    # fifth wheel: mount + plate
    parts.append(box(9, 29, -7, 7, 12, 15.2))
    plate = box(8, 30, -10, 10, 15, FW_TOP)
    plate = try_fillet(plate, "|Z", 3)
    parts.append(plate)
    # DPF / battery boxes behind the cab (also hold up the exhaust stacks)
    parts.append(both_sides(try_fillet(box(34.5, 40.5, 9.5, 16.6, TRACTOR_FLOOR, 13.5), "|Z", 1.2)))
    # lower body under cab + hood
    lower = box(40, 113, -16.5, 16.5, TRACTOR_FLOOR, 13.2)
    lower = try_fillet(lower, cq.selectors.BoxSelector((100, -99, -99), (200, 99, 99)), 2.5)
    parts.append(lower)
    # fuel tanks with straps
    tank = cyl("x", (13.2, 8.4), 4.6, 45, 72)
    tank = try_fillet(tank, "%CIRCLE", 1.5)
    for sx in (50.5, 66.5):
        tank = tank.union(cyl("x", (13.2, 8.4), 4.95, sx, sx + 1.0))
    parts.append(both_sides(tank))
    # front fenders
    fender = box(87, 113, 11.5, 16.6, 12.5, 17.8)
    fender = try_fillet(fender, zbox(15), 1.6)
    parts.append(both_sides(fender))
    # cab + sleeper (side profile)
    cab = prism_xz([(40, 13), (40, 50), (60, 50), (72, 45.5), (76, 31), (76, 13)], -16.5, 16.5)
    cab = try_fillet(cab, zbox(20), 2.5)
    parts.append(cab)
    # hood
    hood = prism_xz([(74, 13), (74, 31.5), (109, 28.6), (114, 25.5), (114, 13)], -12.5, 12.5)
    hood = try_fillet(hood, cq.selectors.BoxSelector((76, -99, 20), (999, 99, 99)), 3.0)
    parts.append(hood)
    # bumper
    bumper = box(112.5, 117.5, -17, 17, TRACTOR_FLOOR, 10.8)
    bumper = try_fillet(bumper, cq.selectors.BoxSelector((115, -99, -99), (999, 99, 99)), 1.2)
    parts.append(bumper)
    # exhaust stacks with heat shields
    for y in (13.4, -13.4):
        parts.append(cyl("z", (38.9, y), 1.7, 13.0, 62.0))
        parts.append(cyl("z", (38.9, y), 2.05, 30.0, 44.0))
    # roof marker lights
    for y in (-6, -3, 0, 3, 6):
        parts.append(box(70.6, 72.2, y - 0.8, y + 0.8, 45.4, 47.0))

    t = union_all(parts)

    # ---- cuts
    cuts = []
    # front wheel wells
    cuts.append(both_sides(cyl("y", (FRONT_AXLE_X, AXLE_Z), R + 1.8, 10.8, 25)))
    # axle holes
    cuts.append(both_sides(cyl("y", (FRONT_AXLE_X, AXLE_Z), HOLE_D / 2, 10.8 - HOLE_DEPTH, 11)))
    for x in REAR_AXLES_X:
        cuts.append(both_sides(cyl("y", (x, AXLE_Z), HOLE_D / 2, 8.2 - HOLE_DEPTH, 8.4)))
    # kingpin hole + slot opening to the rear with a V lead-in
    cuts.append(cyl("z", (FW_X, 0), 2.7, 12.0, 20))
    cuts.append(box(6, FW_X, -2.7, 2.7, 12.0, 20))
    vee = (cq.Workplane("XY").polyline([(7, -6.5), (13, -2.7), (13, 2.7), (7, 6.5)]).close()
           .extrude(3).translate((0, 0, FW_TOP - 1.2)))
    cuts.append(vee)
    # windshield (two panes, recessed 0.6 mm into the sloped glass line)
    ang = math.degrees(math.atan2(76 - 72, 45.5 - 31))
    for yc in (7.5, -7.5):
        pane = (cq.Workplane("XY").box(1.2, 13.2, 11.5)
                .rotate((0, 0, 0), (0, 1, 0), -ang).translate((73.95, yc, 38.4)))
        cuts.append(pane)
    # side windows
    cuts.append(both_sides(prism_xz([(63.5, 33), (73.2, 33), (70.2, 44), (63.5, 44)], 15.9, 17.5)))
    sw = try_fillet(box(46, 55, 15.95, 17.5, 39, 43.5), "|Y", 1.4)
    cuts.append(both_sides(sw))
    # door seams (thin grooves)
    cuts.append(both_sides(box(61.5, 61.9, 16.2, 17.5, 14.5, 45)))
    # grille slots + headlights
    for i in range(7):
        y = -7.2 + i * 2.4
        cuts.append(box(113.3, 115, y - 0.55, y + 0.55, 15.0, 23.5))
    cuts.append(both_sides(box(112.4, 114, 12.6, 15.8, 13.6, 15.8)))
    # steps in the lower body
    for z in (6.0, 9.4):
        cuts.append(both_sides(box(73, 78.5, 15.4, 17.5, z, z + 1.6)))
    for c in cuts:
        t = t.cut(c)
    # flat bottom
    t = t.intersect(box(-10, 130, -30, 30, TRACTOR_FLOOR, 100))
    return t


# ---------------- WHEELS (built axis +Z, outer face at z=0, pin pointing up)
def build_wheel(width, dual):
    w = cq.Workplane("XY").circle(R).extrude(width)
    w = w.faces(">Z").edges().chamfer(0.7).faces("<Z").edges().chamfer(0.7)
    for i in range(18):
        g = box(R - 0.55, R + 1, -0.45, 0.45, 1.1, width - 1.1).rotate((0, 0, 0), (0, 0, 1), i * 20)
        w = w.cut(g)
    if dual:
        ring = cyl("z", (0, 0), R + 1, width / 2 - 0.4, width / 2 + 0.4).cut(cyl("z", (0, 0), R - 0.9, 0, width))
        w = w.cut(ring)
    w = w.cut(cyl("z", (0, 0), 4.6, -1, 0.8))                       # rim recess
    hub = cyl("z", (0, 0), 4.6, 0.8, 1.4).union(cyl("z", (0, 0), 2.0, 0.0, 0.8))
    gap = 0.3
    pin = cyl("z", (0, 0), PIN_D / 2, width - 0.1, width + gap + 5.8)
    pin = pin.faces(">Z").edges().chamfer(0.4)
    black = w.union(pin).cut(hub)
    return black, hub


def place_wheel(mesh, x, y_outer, side):
    m = mesh.copy()
    ang = 90 if side > 0 else -90
    m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(ang), (1, 0, 0)))
    m.apply_translation((x, side * y_outer, AXLE_Z))
    return m


# ---------------- TRAILER (local: front face at x=0, extends to x=-210)
def build_trailer(side_text: str, font: str):
    L, H = TRAILER_L, TRAILER_HALF_W
    bx = box(-L, 0, -H, H, TRAILER_FLOOR, TRAILER_TOP)
    bx = try_fillet(bx, "|Z", 1.5)
    adds = []
    # top + bottom rails
    adds.append(both_sides(box(-L + 0.8, -0.8, H - 0.4, H + 0.5, TRAILER_TOP - 2.0, TRAILER_TOP)))
    adds.append(both_sides(box(-L + 0.8, -0.8, H - 0.4, H + 0.6, TRAILER_FLOOR, TRAILER_FLOOR + 2.4)))
    if not side_text:
        x = -12.0
        while x > -L + 8:
            adds.append(both_sides(box(x - 0.5, x + 0.5, H - 0.4, H + 0.35, TRAILER_FLOOR + 2.4, TRAILER_TOP - 2.0)))
            x -= 14.0
    # rear doors: lock rods, handles, hinges
    rx = -L
    for y in (-12.5, -4.0, 4.0, 12.5):
        adds.append(cyl("z", (rx, y), 0.75, TRAILER_FLOOR + 1.5, TRAILER_TOP - 1.5))
        adds.append(box(rx - 1.0, rx + 0.2, y - 0.6, y + 2.2, 34, 35.4))
    for z in (24, 39, 54):
        adds.append(both_sides(box(rx - 0.8, rx + 0.2, 14.2, 16.4, z - 1.2, z + 1.2)))
    trailer_box = bx
    for a in adds:
        trailer_box = trailer_box.union(a)
    trailer_box = trailer_box.cut(box(rx - 1, rx + 0.4, -0.25, 0.25, TRAILER_FLOOR + 1, TRAILER_TOP - 1))

    # ---- undercarriage (black)
    u = []
    u.append(box(-30, -2, -15, 15, FW_TOP, TRAILER_FLOOR))                           # coupler plate
    kp = cyl("z", (-KINGPIN_FROM_FRONT, 0), 2.3, 12.8, FW_TOP + 0.5)
    kp = kp.faces("<Z").edges().chamfer(0.6)
    u.append(kp)
    u.append(both_sides(box(-186, -30, 4.0, 6.5, FW_TOP, TRAILER_FLOOR)))           # main rails
    # landing gear
    lgx = -50
    for y in (11, -11):
        u.append(box(lgx - 1.3, lgx + 1.3, y - 1.3, y + 1.3, 1.0, TRAILER_FLOOR))
        u.append(box(lgx - 2.3, lgx + 2.3, y - 1.7, y + 1.7, 1.0, 2.2))
    u.append(box(lgx - 0.8, lgx + 0.8, -11, 11, 8.0, 9.6))
    u.append(box(lgx - 0.6, lgx + 0.6, -11, -15.5, 11.5, 12.7).union(box(lgx - 0.6, lgx + 0.6, -16, -14.8, 9.5, 12.7)))
    # slider / bogie that carries the axles
    u.append(box(-194, -158, -8.2, 8.2, 3.6, TRAILER_FLOOR))
    # mudflaps
    u.append(both_sides(box(-196.2, -195.0, 7.5, 16.6, 5.0, TRAILER_FLOOR)))
    # rear bumper (ICC bar)
    for y in (13, -13):
        u.append(box(-208.8, -206.6, y - 1.1, y + 1.1, 7.0, TRAILER_FLOOR))
    u.append(box(-209.6, -206.6, -15.5, 15.5, 5.8, 8.4))
    under = union_all(u)
    for x in TRAILER_AXLES_X:
        under = under.cut(both_sides(cyl("y", (x, AXLE_Z), HOLE_D / 2, 8.2 - HOLE_DEPTH, 8.4)))

    text_mesh = None
    if side_text:
        g = text.text_geom(side_text, font)
        x0, y0, x1, y1 = g.bounds
        cap = text.cap_height(font)
        max_w = L - 30
        s = min(15.0 / cap, max_w / (x1 - x0))
        g = affinity.scale(g, s, s, origin=(0, 0))
        x0, y0, x1, y1 = g.bounds
        g = affinity.translate(g, -(x0 + x1) / 2, -(y0 + y1) / 2)
        slab = geom.manifold_to_mesh(geom.extrude(g, 0.8, 0))    # text in XY, raised along +Z
        meshes = []
        zc = (TRAILER_FLOOR + TRAILER_TOP) / 2 + 1
        xc = -L / 2
        for side in (1, -1):
            m = slab.copy()
            # map text +X -> reading direction, text +Y -> up (+Z), extrude +Z -> outward (side*Y)
            if side > 0:   # viewer at +Y reads toward -X
                R_ = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]])
            else:          # viewer at -Y reads toward +X
                R_ = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
            T = np.eye(4)
            T[:3, :3] = R_
            m.apply_transform(T)
            m.apply_translation((xc, side * H, zc))
            if m.volume < 0:
                m.invert()
            meshes.append(m)
        text_mesh = trimesh.util.concatenate(meshes)
    return trailer_box, under, text_mesh


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cab-color", default="black")
    p.add_argument("--trailer-color", default="white")
    p.add_argument("--chassis-color", default="black", help="Trailer undercarriage + wheels")
    p.add_argument("--hub-color", default="silver", help="Hubcaps (only matters with AMS)")
    p.add_argument("--side-text", default="", help="Optional raised text on both trailer sides")
    p.add_argument("--font", default="bungee")
    p.add_argument("--out", default=None)
    p.add_argument("--no-render", action="store_true")
    a = p.parse_args(argv)

    cab_c, tr_c = printer.color_hex(a.cab_color), printer.color_hex(a.trailer_color)
    ch_c, hub_c = printer.color_hex(a.chassis_color), printer.color_hex(a.hub_color)
    out = Path(a.out) if a.out else ROOT / "output" / "semi-truck"

    tractor = geom.cq_to_mesh(build_tractor())
    fw_black, fw_hub = (geom.cq_to_mesh(x, tol=0.02) for x in build_wheel(FRONT_W, False))
    dw_black, dw_hub = (geom.cq_to_mesh(x, tol=0.02) for x in build_wheel(DUAL_W, True))
    tbox_cq, under_cq, text_mesh = build_trailer(a.side_text, a.font)
    tbox, under = geom.cq_to_mesh(tbox_cq), geom.cq_to_mesh(under_cq)

    # ---------- assembled preview (display coords)
    TX = FW_X + KINGPIN_FROM_FRONT        # trailer-local x=0 sits here
    def tr(m):
        m = m.copy()
        m.apply_translation((TX, 0, 0))
        return m

    wheel_slots = [(FRONT_AXLE_X, 16.6, fw_black, fw_hub)]
    wheel_slots += [(x, 17.0, dw_black, dw_hub) for x in REAR_AXLES_X]
    wheel_slots += [(x + TX, 17.0, dw_black, dw_hub) for x in TRAILER_AXLES_X]
    scene = [(tractor, cab_c), (tr(tbox), tr_c), (tr(under), ch_c)]
    if text_mesh is not None:
        scene.append((tr(text_mesh), ch_c))
    for x, yo, b, h in wheel_slots:
        for side in (1, -1):
            scene.append((place_wheel(b, x, yo, side), ch_c))
            scene.append((place_wheel(h, x, yo, side), hub_c))

    pngs = []
    if not a.no_render:
        pngs = render.render(scene, out / "preview",
                             views=[("hero", -38, 22), ("side", -90, 6), ("rear", -150, 25)],
                             size=(1600, 900))
        # the two print plates, as they sit on the bed
    # ---------- print plates
    # Plate 1: tractor upright + 10 wheels laid flat
    t_print = tractor.copy()
    t_print.apply_translation((0, 0, -TRACTOR_FLOOR))
    tb = t_print.bounds
    t_print.apply_translation((-(tb[0][0] + tb[1][0]) / 2, 30 - tb[0][1], 0))
    wheels_b, wheels_h = [], []
    layout = [(fw_black, fw_hub)] * 2 + [(dw_black, dw_hub)] * 8
    for i, (b, h) in enumerate(layout):
        cx = -50 + (i % 5) * 25
        cy = 0 if i < 5 else -25
        for src, dst in ((b, wheels_b), (h, wheels_h)):
            m = src.copy()
            m.apply_translation((cx, cy, 0))
            dst.append(m)
    plate1 = export.Plate("tractor-and-wheels", [
        export.Part("tractor", t_print, cab_c, f"{a.cab_color} PLA"),
        export.Part("wheels", trimesh.util.concatenate(wheels_b), ch_c, f"{a.chassis_color} PLA"),
        export.Part("hubcaps", trimesh.util.concatenate(wheels_h), hub_c, f"{a.hub_color} PLA (AMS only)"),
    ])

    # Plate 2: trailer upside down
    flip = trimesh.transformations.rotation_matrix(math.pi, (1, 0, 0))
    def flipped(m):
        m = m.copy()
        m.apply_transform(flip)
        m.apply_translation((TRAILER_L / 2, 0, TRAILER_TOP))
        return m
    tparts = [export.Part("trailer-box", flipped(tbox), tr_c, f"{a.trailer_color} PLA"),
              export.Part("undercarriage", flipped(under), ch_c, f"{a.chassis_color} PLA")]
    if text_mesh is not None:
        tparts.append(export.Part("side-text", flipped(text_mesh), ch_c, "accent (AMS) or same as box"))
    plate2 = export.Plate("trailer", tparts)

    plate_pngs = []
    if not a.no_render:
        plate_pngs += render.render([(p.mesh, p.color) for p in plate1.parts], out / "plate1",
                                    views=[("bed", -60, 40)], size=(1200, 800))
        plate_pngs += render.render([(p.mesh, p.color) for p in plate2.parts], out / "plate2",
                                    views=[("bed", -60, 35)], size=(1200, 800))

    results = [export.save_plate(plate1, out, "Semi truck"), export.save_plate(plate2, out, "Semi truck")]
    swap_z = TRAILER_TOP - TRAILER_FLOOR
    notes = f"""# Semi truck + trailer

Assembled: about {117.5 - (TX - TRAILER_L):.0f} mm long (tractor 118 mm, trailer {TRAILER_L:.0f} mm), about 6 cm tall.
Two prints, no supports needed for either.

## Print 1: tractor + wheels (`tractor-and-wheels.stl`), all {a.cab_color}
Print as-is: the cab stands on its flat bottom and the wheels lie flat with pins up.
Settings: 0.20 mm Standard, 3 walls, 15% infill, **no supports**.
Optional with AMS: open `tractor-and-wheels__multicolor.3mf` and give `hubcaps` {a.hub_color} filament
(if wheels and hubcaps load as separate objects, select both, right-click > *Assemble*, then set the colors).
(No AMS? Print it all black and dab the hubcaps with a silver paint marker.)

## Print 2: trailer (`trailer.stl`), printed UPSIDE DOWN
**No AMS (one manual swap):** slice `trailer.stl`, go to Preview, drag the layer
slider to **{swap_z + printer.LAYER:.2f} mm**, right-click **+** and pick *Add color change*.
Start with {a.trailer_color}. The P2S pauses at that layer, then you load {a.chassis_color} for the undercarriage.
**With AMS:** open `trailer__multicolor.3mf`, answer **Yes** to "load as a single
object with multiple parts", then pick the filament for each part.
Settings: 0.20 mm Standard, 3 walls, 15% infill, **no supports**. Use a brim if your plate is not super clean
(the landing-gear legs are tall and thin).

## Assembly
1. Push each wheel's pin into its hole: the 2 narrow wheels go on the front axle; the 8 wide (dual) wheels go on the
   tractor's rear axles and the trailer. Add a tiny drop of super glue for a display model.
   If a hole is tight, twist a 1/8" drill bit through it by hand.
2. Set the trailer on the tractor so the kingpin (the peg under the trailer's front) slides into the slot of
   the fifth wheel (the plate behind the cab). It will hook and unhook like the real thing.
"""
    if a.side_text:
        notes += f"\nSide text: \"{a.side_text}\" is raised on both trailer sides. Without AMS it prints in the trailer color; color the letter tops with a black paint marker for contrast.\n"
    (out / "PRINT_NOTES.md").write_text(notes)
    print(json.dumps({"out": str(out), "plates": results,
                      "previews": [str(x) for x in pngs + plate_pngs]}, indent=2))


if __name__ == "__main__":
    main()
