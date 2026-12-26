#!/usr/bin/env python3
"""Generate standard ROS 2 nav2_map_server occupancy maps (.pgm + .yaml) directly from our floor layouts.

Ensures 100% geometric consistency between MuJoCo walls/obstacles/racks and Nav2's static costmap layer
for `warehouse`, `multiroom`, `multistory_f1`, and `multistory_f2`.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import layout as L_WH
import layout_multiroom as L_MR
import layout_multistory as L_MS

HERE = Path(__file__).resolve().parent
MAPS_DIR = HERE / "maps"


def rasterize_map(room: dict, footprints: list, res: float = 0.05, pad_cells: int = 4) -> tuple[np.ndarray, tuple[float, float]]:
    """Build a uint8 occupancy grid (254=free, 0=occupied) in ROS map_server orientation (row 0 = ymax)."""
    x0 = room["x0"] - pad_cells * res
    y0 = room["y0"] - pad_cells * res
    x1 = room["x1"] + pad_cells * res
    y1 = room["y1"] + pad_cells * res
    nx = int(math.ceil((x1 - x0) / res))
    ny = int(math.ceil((y1 - y0) / res))

    xs = x0 + (np.arange(nx) + 0.5) * res
    ys = y0 + (np.arange(ny) + 0.5) * res
    X, Y = np.meshgrid(xs, ys, indexing="xy")              # shape (ny, nx): row 0 = y0

    # Everything outside room interior is occupied (outer walls)
    occ = (X <= room["x0"]) | (X >= room["x1"]) | (Y <= room["y0"]) | (Y >= room["y1"])
    for fp in footprints:
        if fp[0] == "cyl":
            _, cx, cy, r = fp
            occ |= np.hypot(X - cx, Y - cy) <= r
        else:
            _, cx, cy, hx, hy, yaw = fp
            c, s = math.cos(yaw), math.sin(yaw)
            lx = c * (X - cx) + s * (Y - cy)
            ly = -s * (X - cx) + c * (Y - cy)
            occ |= (np.abs(lx) <= hx) & (np.abs(ly) <= hy)

    img = np.where(occ, 0, 254).astype(np.uint8)
    img = np.flipud(img)                                   # ROS map_server: row 0 = top (+y)
    return img, (float(x0), float(y0))


def write_map(name: str, room: dict, footprints: list, res: float = 0.05, out_dir: Path = MAPS_DIR) -> Path:
    out_dir.mkdir(exist_ok=True)
    img, (ox, oy) = rasterize_map(room, footprints, res=res)
    h, w = img.shape
    pgm_path = out_dir / f"{name}.pgm"
    with open(pgm_path, "wb") as f:
        f.write(f"P5\n{w} {h}\n255\n".encode("ascii"))
        f.write(img.tobytes())
    yaml_path = out_dir / f"{name}.yaml"
    yaml_path.write_text(
        f"image: {pgm_path.name}\n"
        f"mode: trinary\n"
        f"resolution: {res:.4f}\n"
        f"origin: [{ox:.4f}, {oy:.4f}, 0.0]\n"
        f"negate: 0\n"
        f"occupied_thresh: 0.65\n"
        f"free_thresh: 0.25\n"
    )
    return yaml_path


def generate_all(out_dir: Path = MAPS_DIR) -> dict[str, Path]:
    specs = {
        "warehouse": (L_WH.ROOM, L_WH.footprints()),
        "multiroom": (L_MR.ROOM, L_MR.footprints()),
        "multistory_f1": (L_MS.ROOM_F1, L_MS.footprints_f1()),
        "multistory_f2": (L_MS.ROOM_F2, L_MS.footprints_f2()),
    }
    return {k: write_map(k, room, fps, out_dir=out_dir) for k, (room, fps) in specs.items()}


if __name__ == "__main__":
    paths = generate_all()
    for k, p in paths.items():
        print(f"wrote {k}: {p}")
