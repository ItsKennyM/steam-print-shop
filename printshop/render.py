"""Python wrapper for the headless three.js preview renderer (render.cjs)."""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent

# Pure black renders as a featureless blob; preview it as dark charcoal.
_PREVIEW_REMAP = {"#1b1b1d": "#34363b"}


def render(items: list[tuple[trimesh.Trimesh, str]], out_prefix: Path,
           views: list[tuple[str, float, float]] = (("hero", -60, 28),),
           size: tuple[int, int] = (1400, 1000), background: str = "#eef1f5") -> list[Path]:
    """items: (mesh, '#rrggbb'); color None = invisible, only used to frame the camera.
    views: (name, azimuth_deg, elevation_deg).
    Azimuth is measured from +X toward +Y; -90 looks from the front (-Y)."""
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        meshes = []
        for i, (m, color) in enumerate(items):
            tri = np.asarray(m.vertices, dtype=np.float32)[np.asarray(m.faces)].reshape(-1)
            (td / f"m{i}.bin").write_bytes(tri.astype("<f4").tobytes())
            if color is None:
                meshes.append({"file": f"m{i}.bin", "color": "#000000", "fitOnly": True})
                continue
            c = _PREVIEW_REMAP.get(color.lower(), color)
            meshes.append({"file": f"m{i}.bin", "color": c,
                           "roughness": 0.45 if c != color else 0.6})
        (td / "scene.json").write_text(json.dumps({
            "width": size[0], "height": size[1], "background": background,
            "meshes": meshes,
            "views": [{"name": n, "az": a, "el": e} for n, a, e in views],
        }))
        res = subprocess.run(["node", str(HERE / "render.cjs"), str(td), str(out_prefix)],
                             capture_output=True, text=True, timeout=600)
        if res.returncode != 0:
            raise RuntimeError(f"render failed:\n{res.stdout}\n{res.stderr}")
    return [Path(f"{out_prefix}-{n}.png") for n, _, _ in views]
