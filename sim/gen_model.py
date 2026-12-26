#!/usr/bin/env python3
"""Generate the SLAM test model from unitree_rl_gym's g1_12dof.xml.

- Copies g1_12dof.xml and injects the Livox Mid-360 frame, an IMU site at the
  Mid-360's internal IMU position (derived from FAST-LIO's mid360.yaml
  extrinsic), and gyro/accelerometer sensors.
- Writes scene_slam.xml: a closed room with a central block, boxes and pillars,
  so the lidar always sees 3D structure.

The upstream repo is never modified.
"""
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = Path("/home/kt/humanoid/unitree_rl_gym/resources/robots/g1_description/g1_12dof.xml")

# mid360_link relative to torso_link in g1_12dof.urdf (torso frame == pelvis frame in the fused MJCF)
LIDAR_POS = np.array([0.0002835, 0.00003, 0.41618])
LIDAR_PITCH = 0.04014257279586953

# FAST-LIO mid360.yaml: extrinsic_T is the lidar origin expressed in the IMU frame, extrinsic_R = I.
EXTRINSIC_T = np.array([-0.011, -0.02329, 0.04412])


# Walking loop used by record_bag.py (x, y corners). Every obstacle must stay clear of it.
LOOP = [(7.0, -3.0), (7.0, 3.0), (-1.0, 3.0), (-1.0, -3.0)]
MIN_CLEARANCE = 0.8  # m between the loop centre-line and any obstacle surface


def loop_clearance(footprint):
    """Smallest distance from the closed loop to an obstacle footprint.

    footprint = ("box", cx, cy, hx, hy) or ("cyl", cx, cy, r)."""
    pts = []
    for a, b in zip(LOOP, LOOP[1:] + LOOP[:1]):
        a, b = np.array(a), np.array(b)
        pts.append(a + np.linspace(0, 1, 400)[:, None] * (b - a))
    pts = np.concatenate(pts)
    if footprint[0] == "box":
        _, cx, cy, hx, hy = footprint
        dx = np.maximum(np.abs(pts[:, 0] - cx) - hx, 0)
        dy = np.maximum(np.abs(pts[:, 1] - cy) - hy, 0)
        return float(np.min(np.hypot(dx, dy)))
    _, cx, cy, r = footprint
    return float(np.min(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)) - r)


# Approach fan of the docking trials: starts 3-6 m from the goal, within FAN_HALF_DEG of the aisle axis (-x).
FAN_HALF_DEG = 45.0
WH = dict(x0=-9.5, x1=1.8, y0=-5.2, y1=5.2, H=3.2)      # room interior; the east wall is 0.75 m behind the rack
WH_CLEARANCE = 0.8


def fan_clearance(footprint, n=400):
    """Smallest distance from any straight path (start in the fan -> the goal at the origin) to an obstacle."""
    rng = np.random.default_rng(0)
    r = rng.uniform(3.0, 6.0, n)
    phi = np.pi + rng.uniform(-1, 1, n) * np.radians(FAN_HALF_DEG)
    starts = np.stack([r * np.cos(phi), r * np.sin(phi)], axis=1)
    pts = np.concatenate([s + np.linspace(0, 1, 60)[:, None] * (-s) for s in starts])
    if footprint[0] == "box":
        _, cx, cy, hx, hy = footprint
        return float(np.min(np.hypot(np.maximum(np.abs(pts[:, 0] - cx) - hx, 0), np.maximum(np.abs(pts[:, 1] - cy) - hy, 0))))
    _, cx, cy, rad = footprint
    return float(np.min(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)) - rad)


def warehouse_scene(dock_scene_text, rack_xml):
    """scene_warehouse.xml: the dock scene plus walls, ceiling, clutter and the rack.  Obstacles are asserted to stay
    WH_CLEARANCE away from every straight path of the approach fan."""
    x0, x1, y0, y1, H = (WH[k] for k in ("x0", "x1", "y0", "y1", "H"))
    geoms, foot = [], {}

    def box(name, pos, half, rgba, obstacle=True):
        geoms.append(f'    <geom name="{name}" type="box" pos="{fmt(pos)}" size="{fmt(half)}" rgba="{rgba}"/>')
        if obstacle:
            foot[name] = ("box", pos[0], pos[1], half[0], half[1])

    def cyl(name, pos, r, hh, rgba):
        geoms.append(f'    <geom name="{name}" type="cylinder" pos="{fmt(pos)}" size="{r} {hh}" rgba="{rgba}"/>')
        foot[name] = ("cyl", pos[0], pos[1], r)

    xm, ym, hx, hy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    wall = "0.75 0.75 0.78 1"
    box("wh_wall_w", (x0 - 0.1, ym, H / 2), (0.1, hy + 0.2, H / 2), wall, obstacle=False)
    box("wh_wall_e", (x1 + 0.1, ym, H / 2), (0.1, hy + 0.2, H / 2), wall, obstacle=False)
    box("wh_wall_s", (xm, y0 - 0.1, H / 2), (hx + 0.2, 0.1, H / 2), wall, obstacle=False)
    box("wh_wall_n", (xm, y1 + 0.1, H / 2), (hx + 0.2, 0.1, H / 2), wall, obstacle=False)
    box("wh_ceiling", (xm, ym, H + 0.05), (hx + 0.2, hy + 0.2, 0.05), "0.85 0.85 0.85 1", obstacle=False)
    box("wh_pallets_n", (-1.0, 4.5, 0.6), (0.5, 0.5, 0.6), "0.65 0.5 0.35 1")
    box("wh_pallets_s", (-1.0, -4.5, 0.6), (0.5, 0.5, 0.6), "0.65 0.5 0.35 1")
    cyl("wh_column_n", (-6.5, 4.6, H / 2), 0.3, H / 2, "0.5 0.55 0.65 1")
    cyl("wh_column_s", (-6.5, -4.6, H / 2), 0.3, H / 2, "0.5 0.55 0.65 1")
    box("wh_machine_a", (-8.8, 2.5, 0.5), (0.5, 0.8, 0.5), "0.55 0.45 0.45 1")
    box("wh_machine_b", (-8.8, -2.5, 0.8), (0.5, 0.6, 0.8), "0.45 0.5 0.55 1")
    report = {n: round(fan_clearance(fp), 2) for n, fp in foot.items()}
    bad = {n: c for n, c in report.items() if c < WH_CLEARANCE}
    assert not bad, f"warehouse obstacles too close to the approach fan (need >= {WH_CLEARANCE} m): {bad}"
    text = dock_scene_text.replace("g1 dock scene", "g1 warehouse scene").replace(
        "  </worldbody>", "\n".join(geoms) + "\n" + rack_xml + "\n  </worldbody>")
    text = text.replace('<statistic center="0 0 0.8" extent="3"/>', '<statistic center="-3 0 1" extent="8"/>')
    return text, report


def segment_clearance(footprint, a, b, n=120):
    """Smallest distance from the straight segment a -> b to an obstacle footprint ("box", cx, cy, hx, hy) | ("cyl", cx, cy, r)."""
    pts = np.array(a) + np.linspace(0, 1, n)[:, None] * (np.array(b) - np.array(a))
    if footprint[0] == "box":
        _, cx, cy, hx, hy = footprint
        return float(np.min(np.hypot(np.maximum(np.abs(pts[:, 0] - cx) - hx, 0), np.maximum(np.abs(pts[:, 1] - cy) - hy, 0))))
    _, cx, cy, rad = footprint
    return float(np.min(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)) - rad)


def mission_scene(dock_scene_text, rack_a_xml, rack_b_xml, extra_xml="", scene_name="mission"):
    """scene_mission.xml (Step 4): the warehouse made longer, two racks (A picks, B places) and more clutter.  Layout data
    in layout.py.  Obstacles are asserted WH_CLEARANCE away from the approach fan of A and from B's straight final approach."""
    import layout
    x0, x1, y0, y1, H = (layout.ROOM[k] for k in ("x0", "x1", "y0", "y1", "H"))
    geoms, foot = [], {}

    def box(name, pos, half, rgba, obstacle=False):
        geoms.append(f'    <geom name="{name}" type="box" pos="{fmt(pos)}" size="{fmt(half)}" rgba="{rgba}"/>')

    xm, ym, hx, hy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    wall = "0.75 0.75 0.78 1"
    box("wh_wall_w", (x0 - 0.1, ym, H / 2), (0.1, hy + 0.2, H / 2), wall)
    box("wh_wall_e", (x1 + 0.1, ym, H / 2), (0.1, hy + 0.2, H / 2), wall)
    box("wh_wall_s", (xm, y0 - 0.1, H / 2), (hx + 0.2, 0.1, H / 2), wall)
    box("wh_wall_n", (xm, y1 + 0.1, H / 2), (hx + 0.2, 0.1, H / 2), wall)
    box("wh_ceiling", (xm, ym, H + 0.05), (hx + 0.2, hy + 0.2, 0.05), "0.85 0.85 0.85 1")
    for name, kind, cx, cy, size, hh, rgba in layout.OBSTACLES:
        if kind == "box":
            box(name, (cx, cy, hh), (size[0], size[1], hh), rgba)
            foot[name] = ("box", cx, cy, size[0], size[1])
        else:
            geoms.append(f'    <geom name="{name}" type="cylinder" pos="{fmt((cx, cy, hh))}" size="{size[0]} {hh}" rgba="{rgba}"/>')
            foot[name] = ("cyl", cx, cy, size[0])
    xa, ya = layout.pre_dock("A")
    xb, yb = layout.pre_dock("B")
    report = {}
    for n, fp in foot.items():
        approach_b = segment_clearance(fp, (xb, yb), layout.STATIONS["B"][:2])
        report[n] = (round(fan_clearance(fp), 2), round(approach_b, 2))
    bad = {n: c for n, c in report.items() if min(c) < WH_CLEARANCE}
    assert not bad, f"mission obstacles too close to the approach fan of A / the final approach of B (need >= {WH_CLEARANCE} m): {bad}"
    text = dock_scene_text.replace("g1 dock scene", f"g1 {scene_name} scene").replace(
        "  </worldbody>", "\n".join(geoms) + "\n" + rack_a_xml + "\n" + rack_b_xml + ("\n" + extra_xml if extra_xml else "") + "\n  </worldbody>")
    text = text.replace('<statistic center="0 0 0.8" extent="3"/>', '<statistic center="-7 0 1" extent="12"/>')
    return text, report


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def fmt(v):
    return " ".join(f"{x:.7g}" for x in v)


def main():
    R = rot_y(LIDAR_PITCH)
    imu_pos = LIDAR_POS - R @ EXTRINSIC_T  # IMU frame has the same orientation as the lidar

    text = SRC.read_text()
    sites = (
        f'\n      <site name="mid360" pos="{fmt(LIDAR_POS)}" euler="0 {LIDAR_PITCH:.9g} 0" size="0.01"/>'
        f'\n      <site name="mid360_imu" pos="{fmt(imu_pos)}" euler="0 {LIDAR_PITCH:.9g} 0" size="0.01"/>'
    )
    text, n = re.subn(r'(<joint name="floating_base_joint"[^>]*/>)', r"\1" + sites, text, count=1)
    assert n == 1, "floating_base_joint not found"
    sensors = """
  <sensor>
    <gyro name="mid360_gyro" site="mid360_imu" noise="5e-4"/>
    <accelerometer name="mid360_acc" site="mid360_imu" noise="1e-2"/>
  </sensor>
"""
    text = text.replace("</mujoco>", sensors + "</mujoco>")
    (HERE / "g1_12dof_slam.xml").write_text(text)

    clutter = []  # footprints of obstacles that stand inside the room (not the walls)

    def box(name, pos, half, rgba="0.55 0.5 0.45 1", clutter_item=True):
        if clutter_item:
            clutter.append((name, ("box", pos[0], pos[1], half[0], half[1])))
        return f'    <geom name="{name}" type="box" pos="{fmt(pos)}" size="{fmt(half)}" rgba="{rgba}"/>'

    def cyl(name, pos, r, hh, rgba="0.45 0.5 0.6 1"):
        clutter.append((name, ("cyl", pos[0], pos[1], r)))
        return f'    <geom name="{name}" type="cylinder" pos="{fmt(pos)}" size="{r} {hh}" rgba="{rgba}"/>'

    H = 3.0  # ceiling height
    env = [
        # room x in [-3, 9], y in [-5, 5]
        box("wall_w", (-3.1, 0, H / 2), (0.1, 5.2, H / 2), clutter_item=False),
        box("wall_e", (9.1, 0, H / 2), (0.1, 5.2, H / 2), clutter_item=False),
        box("wall_s", (3, -5.1, H / 2), (6.2, 0.1, H / 2), clutter_item=False),
        box("wall_n", (3, 5.1, H / 2), (6.2, 0.1, H / 2), clutter_item=False),
        box("ceiling", (3, 0, H + 0.05), (6.2, 5.2, 0.05), "0.8 0.8 0.8 1", clutter_item=False),
        # central block and clutter (checked below to stay >= MIN_CLEARANCE from the walking loop)
        box("block_c", (3, 0, 0.75), (1.0, 1.0, 0.75), "0.6 0.35 0.3 1"),
        box("box_a", (1.0, 4.3, 0.4), (0.5, 0.5, 0.4)),
        box("box_b", (5.0, 4.4, 0.6), (0.7, 0.4, 0.6)),
        box("box_c", (8.3, 1.5, 0.3), (0.5, 0.8, 0.3)),
        box("box_d", (-2.3, -1.0, 0.9), (0.5, 0.7, 0.9)),
        box("box_e", (4.0, -4.3, 0.5), (1.0, 0.4, 0.5)),
        cyl("pillar_a", (8.2, -4.0, 1.5), 0.3, 1.5),
        cyl("pillar_b", (-2.2, 4.0, 1.5), 0.3, 1.5),
        cyl("pillar_c", (5.5, 0.6, 0.6), 0.25, 0.6),
    ]
    bad = [(n, round(loop_clearance(fp), 2)) for n, fp in clutter if loop_clearance(fp) < MIN_CLEARANCE - 1e-6]
    assert not bad, f"obstacles too close to the walking loop (need >= {MIN_CLEARANCE} m): {bad}"
    print("loop clearance per obstacle [m]:", {n: round(loop_clearance(fp), 2) for n, fp in clutter})
    scene = f"""<mujoco model="g1 slam scene">
  <include file="g1_12dof_slam.xml"/>

  <statistic center="3 0 1" extent="8"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0.2 0.2 0.2"/>
    <global azimuth="-130" elevation="-30"/>
  </visual>

  <asset>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.35 0.4 0.45" rgb2="0.25 0.3 0.35" markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="12 12" reflectance="0.1"/>
  </asset>

  <worldbody>
    <light pos="3 0 2.8" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>
{chr(10).join(env)}
  </worldbody>
</mujoco>
"""
    (HERE / "scene_slam.xml").write_text(scene)

    # open floor only, for controller / docking experiments (no obstacles, no ceiling)
    dock_scene = """<mujoco model="g1 dock scene">
  <include file="g1_12dof_slam.xml"/>

  <statistic center="0 0 0.8" extent="3"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0.2 0.2 0.2"/>
    <global azimuth="-130" elevation="-30"/>
  </visual>

  <asset>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.35 0.4 0.45" rgb2="0.25 0.3 0.35" markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="12 12" reflectance="0.1"/>
  </asset>

  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>
  </worldbody>
</mujoco>
"""
    (HERE / "scene_dock.xml").write_text(dock_scene)

    # the same open floor plus a pallet rack in front of the dock pose (station.py; variants switched at run time)
    import station
    station_scene = dock_scene.replace("g1 dock scene", "g1 station scene").replace(
        "  </worldbody>", station.xml() + "\n  </worldbody>")
    (HERE / "scene_station.xml").write_text(station_scene)

    # a warehouse for FAST-LIO in the loop (Step 3): a closed room, the rack against the east wall, clutter off the
    # approach fan.  An open floor with only a rack is degenerate for a lidar-inertial odometry.
    wh_scene, wh_report = warehouse_scene(dock_scene, station.xml())
    (HERE / "scene_warehouse.xml").write_text(wh_scene)
    print("warehouse clearance to the approach fan [m]:", wh_report)
    # the mission (Step 4): a longer warehouse with the pick rack A (as above) and the place rack B at the far end
    import layout
    ms_scene, ms_report = mission_scene(dock_scene, station.xml(), station.xml(prefix="b_", pose=layout.STATIONS["B"]))
    (HERE / "scene_mission.xml").write_text(ms_scene)
    print("mission clearance (approach fan of A, final approach of B) [m]:", ms_report)
    # Step 5 (vision): the same warehouse, shelf totes are the 30 x 40 x 20 cm tote the robot carries, and one extra tote that moves
    # (a mocap body: the scene moves it from its shelf slot to the robot's chest and on to the shelf at B; contype 0, seen by lidar and camera)
    th = layout.TOTE_HALF
    mocap_tote = (f'    <body name="mission_tote" mocap="true" pos="0 0 -3">\n'
                  f'      <geom name="mission_tote_geom" type="box" size="{fmt(th)}" rgba="0.95 0.6 0.1 1" contype="0" conaffinity="0"/>\n'
                  f'    </body>')
    vs_scene, _ = mission_scene(dock_scene, station.xml(tote_half=th), station.xml(prefix="b_", pose=layout.STATIONS["B"], tote_half=th),
                                extra_xml=mocap_tote, scene_name="vision")
    (HERE / "scene_vision.xml").write_text(vs_scene)
    print("IMU site pos in pelvis frame:", imu_pos)
    print("wrote g1_12dof_slam.xml, scene_slam.xml, scene_dock.xml, scene_station.xml, scene_warehouse.xml, scene_mission.xml, scene_vision.xml")


if __name__ == "__main__":
    main()
