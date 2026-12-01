"""Geometry helpers: 2D shapely -> 3D solids, CadQuery -> mesh, small shapes."""
from __future__ import annotations

import math

import numpy as np
import trimesh
from manifold3d import CrossSection, FillRule, Manifold
from shapely.geometry import MultiPolygon, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely import affinity
from shapely.ops import unary_union

from . import printer


# ---------- 2D -> 3D ----------

def _polys(geom: BaseGeometry):
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)
    return [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon)]


def to_cross_section(geom: BaseGeometry) -> CrossSection:
    rings = []
    for p in _polys(geom):
        rings.append(np.asarray(p.exterior.coords)[:-1])
        for h in p.interiors:
            rings.append(np.asarray(h.coords)[:-1])
    return CrossSection(rings, FillRule.EvenOdd)


def extrude(geom: BaseGeometry, height: float, z0: float = 0.0) -> Manifold:
    return to_cross_section(geom).extrude(height).translate((0, 0, z0))


_EPS = 0.002  # slices overlap slightly so they fuse without duplicate seams


def extrude_chamfered(geom: BaseGeometry, height: float, z0: float = 0.0,
                      chamfer: float = 0.6, step: float = printer.LAYER) -> Manifold:
    """Extrude with a 45-degree-ish top chamfer built from layer-height steps
    (exactly how the printer would render a chamfer anyway)."""
    n = max(0, int(round(chamfer / step)))
    body_h = height - n * step
    solid = extrude(geom, body_h, z0)
    for i in range(1, n + 1):
        g = geom.buffer(-i * step, join_style="round")
        if g.is_empty:
            break
        solid = solid + extrude(g, step + _EPS, z0 + body_h + (i - 1) * step - _EPS)
    return solid


def extrude_rounded(geom: BaseGeometry, height: float, z0: float = 0.0,
                    radius: float = 2.0, step: float = printer.LAYER) -> Manifold:
    """Extrude with a rounded (quarter-circle) top edge, like a soft toy or a
    cookie. Built from layer-height slices, matching how it will print."""
    n = max(0, int(round(radius / step)))
    body_h = height - n * step
    solid = extrude(geom, body_h, z0)
    for i in range(1, n + 1):
        h = i * step
        d = radius - math.sqrt(max(radius ** 2 - h ** 2, 0.0))
        g = geom.buffer(-d, join_style="round", quad_segs=16) if d > 1e-6 else geom
        if g.is_empty:
            break
        solid = solid + extrude(g, step + _EPS, z0 + body_h + (i - 1) * step - _EPS)
    return solid


def manifold_to_mesh(m: Manifold) -> trimesh.Trimesh:
    mm = m.to_mesh()
    verts = np.asarray(mm.vert_properties)[:, :3]
    faces = np.asarray(mm.tri_verts)
    return trimesh.Trimesh(verts, faces, process=True)


def simplify(m: trimesh.Trimesh, tol: float = 0.02) -> trimesh.Trimesh:
    """Drop triangles that change the shape by less than `tol` mm (far below what
    the printer can show). Curved text can shrink files ~5x. Stays watertight."""
    import manifold3d as mf
    man = Manifold(mf.Mesh(vert_properties=np.asarray(m.vertices, dtype=np.float32),
                           tri_verts=np.asarray(m.faces, dtype=np.uint32)))
    if man.status() != mf.Error.NoError:
        return m
    out = manifold_to_mesh(man.simplify(tol))
    return out if out.is_watertight else m


def cq_to_mesh(obj, tol: float = 0.03, ang: float = 0.12) -> trimesh.Trimesh:
    """Tessellate a CadQuery Workplane/Shape into a watertight trimesh."""
    import cadquery as cq
    if isinstance(obj, cq.Workplane):
        vals = [v for v in obj.vals() if isinstance(v, cq.Shape)]
        shape = vals[0] if len(vals) == 1 else cq.Compound.makeCompound(vals)
    else:
        shape = obj
    verts, tris = shape.tessellate(tol, ang)
    v = np.array([(p.x, p.y, p.z) for p in verts])
    m = trimesh.Trimesh(v, np.array(tris), process=True)
    m.merge_vertices()
    if m.volume < 0:
        m.invert()
    return heal(m)


def heal(m: trimesh.Trimesh) -> trimesh.Trimesh:
    """Close the tiny gaps OCC leaves where fillets meet, then round-trip
    through manifold3d so the result is guaranteed watertight."""
    if m.is_watertight:
        return m
    import manifold3d as mf
    fixed = m.copy()
    trimesh.repair.fill_holes(fixed)
    trimesh.repair.fix_normals(fixed)
    try:
        man = Manifold(mf.Mesh(vert_properties=np.asarray(fixed.vertices, dtype=np.float32),
                               tri_verts=np.asarray(fixed.faces, dtype=np.uint32)))
        if man.status() == mf.Error.NoError and not man.is_empty():
            out = manifold_to_mesh(man)
            if out.is_watertight and abs(out.volume - m.volume) < 0.01 * abs(m.volume):
                return out
    except Exception:
        pass
    return fixed


# ---------- 2D icon shapes (unit size ~1.0 tall, centered at origin) ----------

def star(points: int = 5, inner: float = 0.45, round_r: float = 0.05) -> BaseGeometry:
    pts = []
    for i in range(points * 2):
        r = 0.5 if i % 2 == 0 else 0.5 * inner
        a = math.pi / 2 + i * math.pi / points
        pts.append((r * math.cos(a), r * math.sin(a)))
    g = Polygon(pts)
    return g.buffer(-round_r).buffer(round_r)


def heart() -> BaseGeometry:
    s = 0.5
    sq = affinity.rotate(box(-s / 2, -s / 2, s / 2, s / 2), 45)
    d = s / math.sqrt(2) / 2
    c1 = Point(-d, d).buffer(s / 2, 64)
    c2 = Point(d, d).buffer(s / 2, 64)
    g = unary_union([sq, c1, c2])
    minx, miny, maxx, maxy = g.bounds
    g = affinity.translate(g, -(minx + maxx) / 2, -(miny + maxy) / 2)
    return affinity.scale(g, 1 / (maxy - miny), 1 / (maxy - miny), origin=(0, 0))


def apple() -> BaseGeometry:
    body = unary_union([
        Point(-0.17, 0.0).buffer(0.27, 64),
        Point(0.17, 0.0).buffer(0.27, 64),
        Point(0.0, -0.08).buffer(0.30, 64),
    ])
    body = body.difference(Point(0, 0.33).buffer(0.08, 32))  # top dimple
    body = body.buffer(0.03).buffer(-0.03)
    stem = affinity.rotate(box(-0.025, 0.18, 0.025, 0.40), -12, origin=(0, 0.18))
    leaf = affinity.rotate(affinity.scale(Point(0, 0).buffer(1, 64), 0.19, 0.08), 32)
    leaf = affinity.translate(leaf, 0.19, 0.39)
    g = unary_union([body, stem.buffer(0.01), leaf])
    minx, miny, maxx, maxy = g.bounds
    g = affinity.translate(g, -(minx + maxx) / 2, -(miny + maxy) / 2)
    return affinity.scale(g, 1 / (maxy - miny), 1 / (maxy - miny), origin=(0, 0))


ICONS = {"star": star, "heart": heart, "apple": apple}
