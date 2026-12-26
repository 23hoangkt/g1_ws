#!/usr/bin/env python3
"""Build and save per-floor pre-built 3D .pcd maps (PCL v0.7 binary) for FAST-LIO2 Localization.

Follows the standard multi-floor industrial architecture (Open-RMF / Nav2 + per-floor 3D maps):
  - warehouse.pcd      (single-room warehouse, z in [0, 3.2])
  - multiroom.pcd      (3-zone multi-room warehouse, z in [0, 3.2])
  - multistory_f1.pcd  (Floor 1 of 2-story warehouse, z in [-0.1, 3.25])
  - multistory_f2.pcd  (Floor 2 of 2-story warehouse, z in [3.35, 6.65])

Scans permanent building geometry (walls, partitions, doorways, floors, columns, machines, empty rack frames)
using the exact Livox Mid-360 ray pattern from free grid viewpoints on each floor — excluding movable clutter
totes, dynamic actors, and unmapped blockades so the map reflects the static facility.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import mujoco

import layout as L_WH
import layout_multiroom as L_MR
import layout_multistory as L_MS
from icp_domain import voxel_downsample
from lidar_model import MAX_RANGE, MIN_RANGE, hide_robot_geoms, pattern
from mission_domain import GridMap

HERE = Path(__file__).resolve().parent
MAPS_DIR = HERE / "maps"


def save_pcd(path: Path, pts: np.ndarray) -> Path:
    """Write Nx3 float32 points in standard PCL PCD v0.7 binary format."""
    P = np.ascontiguousarray(pts, dtype=np.float32)
    n = len(P)
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z\n"
        "SIZE 4 4 4\n"
        "TYPE F F F\n"
        "COUNT 1 1 1\n"
        f"WIDTH {n}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n}\n"
        "DATA binary\n"
    ).encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header)
        f.write(P.tobytes())
    return path


def load_pcd(path: Path) -> np.ndarray:
    """Read Nx3 float64 points from a PCL PCD v0.7 binary or ascii file."""
    raw = Path(path).read_bytes()
    marker = b"DATA binary\n"
    idx = raw.find(marker)
    if idx >= 0:
        buf = raw[idx + len(marker):]
        return np.frombuffer(buf, dtype=np.float32).reshape(-1, 3).astype(np.float64)
    marker_a = b"DATA ascii\n"
    idx = raw.find(marker_a)
    assert idx >= 0, f"unsupported PCD format in {path}"
    return np.loadtxt(raw[idx + len(marker_a):].decode("ascii").splitlines(), dtype=np.float64).reshape(-1, 3)


def scan_floor_pcd(scene_xml: str, room: dict, footprints: list, floor_z: float,
                   z_clip: tuple[float, float], step_m: float = 2.2,
                   rays_per_pose: int = 12000, voxel: float = 0.08) -> np.ndarray:
    """Ray-cast permanent static architecture of one floor from free viewpoints and downsample to a crisp 3D PCD."""
    m = mujoco.MjModel.from_xml_path(str(HERE / scene_xml))
    d = mujoco.MjData(m)
    hide_robot_geoms(m)
    # Hide movable/temporary objects during static mapping (shelf clutter totes, dynamic actors, unmapped blockades, carry tote, support)
    for g in range(m.ngeom):
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
        if any(k in gname for k in ("tote_", "carry_tote", "pick_support", "dec_")) or \
           any(k in bname for k in ("dyn_", "unmapped_block", "carry_tote", "pick_support")):
            m.geom_group[g] = 2
    # Open elevator doors on the mapped floor if present so the elevator landing doorway frame is cleanly mapped
    for bn, yv in (("elev_door_f1_l", 3.15), ("elev_door_f1_r", 6.85), ("elev_door_f2_l", 3.15), ("elev_door_f2_r", 6.85)):
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bn)
        if bid >= 0:
            mid = int(m.body_mocapid[bid])
            d.mocap_pos[mid, 1] = yv
    mujoco.mj_forward(m, d)

    gm = GridMap(room, footprints, res=0.1, inflate=0.65)
    xs = np.arange(room["x0"] + 0.9, room["x1"] - 0.8, step_m)
    ys = np.arange(room["y0"] + 0.9, room["y1"] - 0.8, step_m)
    viewpoints = [(float(x), float(y)) for x in xs for y in ys if gm.free_at(x, y)]
    # Add doorway & station viewpoints so every doorway jamb and rack bay is densely mapped
    for extra in ((-0.97, 0.0), (-5.8, 2.0), (-5.8, 8.2), (-9.7, 5.0), (-1.5, 8.2)):
        if room["x0"] < extra[0] < room["x1"] and room["y0"] < extra[1] < room["y1"] and gm.free_at(*extra):
            viewpoints.append(extra)

    mask = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    dirs = pattern(np.arange(rays_per_pose))
    dist = np.zeros(rays_per_pose)
    geom = np.zeros(rays_per_pose, dtype=np.int32)
    chunks = []
    for vx, vy in viewpoints:
        p = np.array([vx, vy, floor_z + 1.22], dtype=float)
        mujoco.mj_multiRay(m, d, p, dirs.reshape(-1), mask, True, -1, geom, dist, None, rays_per_pose, MAX_RANGE)
        hit = (dist > MIN_RANGE) & (geom >= 0)
        pts = p + dirs[hit] * dist[hit, None]
        keep = (pts[:, 2] >= z_clip[0]) & (pts[:, 2] <= z_clip[1]) & \
               (pts[:, 0] >= room["x0"] - 0.4) & (pts[:, 0] <= room["x1"] + 0.4) & \
               (pts[:, 1] >= room["y0"] - 0.4) & (pts[:, 1] <= room["y1"] + 0.4)
        if np.any(keep):
            chunks.append(pts[keep])
    all_pts = np.vstack(chunks)
    return voxel_downsample(all_pts, voxel)


def generate_all(out_dir: Path = MAPS_DIR) -> dict[str, tuple[Path, int]]:
    specs = {
        "warehouse": ("scene_arms_mission.xml", L_WH.ROOM, L_WH.footprints(), 0.0, (-0.1, 3.25)),
        "multiroom": ("scene_arms_multiroom.xml", L_MR.ROOM, L_MR.footprints(), 0.0, (-0.1, 3.25)),
        "multistory_f1": ("scene_arms_multistory.xml", L_MS.ROOM_F1, L_MS.footprints_f1(), 0.0, (-0.1, 3.25)),
        "multistory_f2": ("scene_arms_multistory.xml", L_MS.ROOM_F2, L_MS.footprints_f2(), L_MS.Z_FLOOR2, (L_MS.Z_FLOOR2 - 0.1, L_MS.Z_FLOOR2 + 3.25)),
    }
    out = {}
    for name, (xml, room, fps, z0, zc) in specs.items():
        pts = scan_floor_pcd(xml, room, fps, z0, zc)
        p = save_pcd(out_dir / f"{name}.pcd", pts)
        out[name] = (p, len(pts))
    return out


if __name__ == "__main__":
    res = generate_all()
    for k, (p, n) in res.items():
        print(f"wrote {k}: {p} ({n} pts, {p.stat().st_size / 1024:.0f} KB)")
