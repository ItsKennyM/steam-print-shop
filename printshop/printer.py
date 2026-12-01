"""Printer profile + design rules for the STEAM lab's Bambu Lab P2S.

Every generator imports these so parts always fit the bed and use
dimensions that print cleanly with the stock 0.4 mm nozzle.
"""

NAME = "Bambu Lab P2S"
BED = (256.0, 256.0, 256.0)  # usable build volume, mm (X, Y, Z)
BED_MARGIN = 5.0             # keep parts this far from the bed edges
NOZZLE = 0.4
LAYER = 0.2                  # default layer height (Bambu "0.20mm Standard")
FIRST_LAYER = 0.2

# Design rules (mm)
MIN_WALL = 0.8        # 2 perimeters at 0.4 nozzle
MIN_TEXT_STROKE = 1.2 # thinner letter strokes print poorly
SLIP_FIT = 0.2        # per side: parts slide together by hand
PRESS_FIT = 0.1       # per side: snug, may need a push or glue
PIN_HOLE_EXTRA = 0.4  # horizontal holes print undersized; add to diameter

# Filament display colors used for previews and 3MF color hints.
COLORS = {
    "black": "#1b1b1d",
    "white": "#f4f4f2",
    "silver": "#a9adb3",
    "gray": "#6b6f76",
    "red": "#d02a2a",
    "orange": "#f07a1a",
    "yellow": "#f5c518",
    "green": "#2e9d4a",
    "blue": "#2b59c3",
    "navy": "#1f2f5c",
    "purple": "#6c3fb5",
    "pink": "#ee6fa5",
    "gold": "#c9a227",
    "brown": "#8a5a32",
    "light-blue": "#8cc8f0",
    "silver-medal": "#c4c8cf",
    "bronze": "#b0703a",
}


def color_hex(c: str) -> str:
    """Accept a color name from COLORS or a #RRGGBB string."""
    c = c.strip()
    if c.lower() in COLORS:
        return COLORS[c.lower()]
    if not c.startswith("#"):
        c = "#" + c
    if len(c) != 7:
        raise ValueError(f"Color must be a name ({', '.join(COLORS)}) or #RRGGBB, got {c!r}")
    return c.lower()


def snap_to_layer(z: float) -> float:
    """Round a height to a whole number of layers so color changes land cleanly."""
    return round(z / LAYER) * LAYER
