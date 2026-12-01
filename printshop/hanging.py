"""Wall-hanging helpers: keyhole slots cut into the back of flat prints.

The back face sits on the build plate (z = 0). Each keyhole is a round
entry for a screw head, a narrow slot that slides up over the screw shank,
and a wider hidden channel behind it that traps the head. Two keyholes at
the same height make a piece hang level.
"""
from __future__ import annotations

import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from . import geom

KH_HEAD, KH_SHANK, KH_SLIDE = 10.0, 4.6, 12.0   # fits #6/#8 pan-head screws or nails
KH_LIP, KH_POCKET = 2.4, 3.0
MIN_THICKNESS = KH_LIP + KH_POCKET + 1.6          # part must be at least this thick


def keyhole_footprint(x, y):
    return unary_union([Point(x, y).buffer(KH_HEAD / 2, quad_segs=16),
                        LineString([(x, y), (x, y + KH_SLIDE)]).buffer(KH_HEAD / 2)])


def keyhole_cut(x, y):
    """Manifold to subtract from a part whose back is at z = 0."""
    entry = Point(x, y).buffer(KH_HEAD / 2, quad_segs=16)
    path = LineString([(x, y), (x, y + KH_SLIDE)])
    slot = path.buffer(KH_SHANK / 2, quad_segs=12)
    channel = path.buffer(KH_HEAD / 2, quad_segs=12)
    return (geom.extrude(entry, KH_LIP + KH_POCKET, -0.01)
            + geom.extrude(slot, KH_LIP + 0.02, -0.01)
            + geom.extrude(channel, KH_POCKET, KH_LIP))


def find_keyholes(shape, min_sep_frac=0.35, clearance=6.0, avoid=None):
    """Two keyholes at the same height, as high and as far apart as possible.
    `avoid`: optional geometry the keyholes must stay clear of."""
    x0, y0, x1, y1 = shape.bounds
    safe = shape.buffer(-clearance)
    if avoid is not None:
        safe = safe.difference(avoid.buffer(clearance))
    for y in np.arange(y1 - KH_SLIDE - KH_HEAD, y0 + (y1 - y0) * 0.35, -2.0):
        xs = [x for x in np.arange(x0, x1, 2.0) if keyhole_footprint(x, y).within(safe)]
        if len(xs) >= 2 and xs[-1] - xs[0] >= min_sep_frac * (x1 - x0):
            return [(xs[0], y), (xs[-1], y)]
    raise ValueError("no room for keyholes")
