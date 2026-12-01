"""Write print-ready files: STL per part, combined STL, multi-color 3MF.

A "plate" = one print job on the P2S. Each plate has one or more colored
parts that are already positioned in print orientation (flat on the bed,
z=0 is the build plate).
"""
from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh

from . import printer


@dataclass
class Part:
    name: str                 # e.g. "letters"
    mesh: trimesh.Trimesh
    color: str                # "#RRGGBB" (preview + 3MF color hint)
    filament: str = ""        # human label, e.g. "White PLA"
    in_combined: bool = True  # False = AMS-only part, left out of the single-color STL


@dataclass
class Plate:
    name: str                 # e.g. "plaque"
    parts: list[Part]
    notes: list[str] = field(default_factory=list)


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "model"


def center_on_bed(plate: Plate) -> None:
    """Move all parts of a plate together so they sit on z=0 centered at
    the bed origin (slicers re-center anyway, but this keeps files tidy)."""
    allv = np.vstack([p.mesh.vertices for p in plate.parts])
    lo, hi = allv.min(0), allv.max(0)
    shift = np.array([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    for p in plate.parts:
        p.mesh.apply_translation(shift)


def check_fit(plate: Plate) -> tuple[float, float, float]:
    allv = np.vstack([p.mesh.vertices for p in plate.parts])
    size = tuple(float(x) for x in (allv.max(0) - allv.min(0)))
    bx, by, bz = printer.BED
    m = printer.BED_MARGIN
    if size[0] > bx - 2 * m or size[1] > by - 2 * m or size[2] > bz:
        raise ValueError(
            f"Plate '{plate.name}' is {size[0]:.0f} x {size[1]:.0f} x {size[2]:.0f} mm, "
            f"too big for the {printer.NAME} ({bx:.0f} x {by:.0f} x {bz:.0f} mm)."
        )
    return size


def write_3mf(parts: list[Part], path: Path, title: str) -> None:
    """Standard 3MF: one mesh object per color, with color hints.
    Bambu Studio: answer YES to 'load as a single object with multiple
    parts', then pick a filament for each part."""
    colors = []
    for p in parts:
        if p.color not in colors:
            colors.append(p.color)
    out = io.StringIO()
    out.write('<?xml version="1.0" encoding="UTF-8"?>\n')
    out.write('<model unit="millimeter" xml:lang="en-US" '
              'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n')
    out.write(f' <metadata name="Title">{_esc(title)}</metadata>\n')
    out.write(' <metadata name="Designer">STEAM Lab Print Shop</metadata>\n')
    out.write(' <resources>\n  <basematerials id="1">\n')
    for i, c in enumerate(colors):
        out.write(f'   <base name="color{i + 1}" displaycolor="{c.upper()}FF"/>\n')
    out.write('  </basematerials>\n')
    for oid, p in enumerate(parts, start=2):
        name = f"{p.name} ({p.filament})" if p.filament else p.name
        out.write(f'  <object id="{oid}" type="model" name="{_esc(name)}" '
                  f'pid="1" pindex="{colors.index(p.color)}">\n   <mesh>\n    <vertices>\n')
        v = p.mesh.vertices
        out.write("".join(f'     <vertex x="{a:.6f}" y="{b:.6f}" z="{c:.6f}"/>\n' for a, b, c in v))
        out.write('    </vertices>\n    <triangles>\n')
        f = p.mesh.faces
        out.write("".join(f'     <triangle v1="{a}" v2="{b}" v3="{c}"/>\n' for a, b, c in f))
        out.write('    </triangles>\n   </mesh>\n  </object>\n')
    out.write(' </resources>\n <build>\n')
    for oid in range(2, len(parts) + 2):
        out.write(f'  <item objectid="{oid}"/>\n')
    out.write(' </build>\n</model>\n')

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml",
                   '<?xml version="1.0" encoding="UTF-8"?>\n'
                   '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
                   '</Types>')
        z.writestr("_rels/.rels",
                   '<?xml version="1.0" encoding="UTF-8"?>\n'
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
                   'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
                   '</Relationships>')
        z.writestr("3D/3dmodel.model", out.getvalue())


def _esc(s: str) -> str:
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
             .replace('"', "&quot;"))


def save_plate(plate: Plate, out_dir: Path, title: str) -> dict:
    """Write all files for one plate. Returns a summary dict."""
    out_dir.mkdir(parents=True, exist_ok=True)
    center_on_bed(plate)
    size = check_fit(plate)
    base = slug(plate.name)
    files = []

    problems = [p.name for p in plate.parts if not p.mesh.is_watertight]

    if len(plate.parts) > 1:
        for p in plate.parts:
            f = out_dir / f"{base}__{slug(p.name)}.stl"
            p.mesh.export(f)
            files.append(f)
        f = out_dir / f"{base}__multicolor.3mf"
        write_3mf(plate.parts, f, f"{title} - {plate.name}")
        files.append(f)
    combined = trimesh.util.concatenate([p.mesh for p in plate.parts if p.in_combined])
    f = out_dir / f"{base}.stl"
    combined.export(f)
    files.append(f)

    return {"plate": plate.name, "size_mm": size, "files": [str(x) for x in files],
            "not_watertight": problems}
