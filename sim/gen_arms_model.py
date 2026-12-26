#!/usr/bin/env python3
"""Generate the 23-DoF G1 (rev_1_0) for the manipulation step, next to the 12-DoF files (which are left untouched).

Why this body: the walking policy was trained on g1_12dof, whose pelvis (17.735 kg) is pelvis 3.81 kg + the upper body of
g1_23dof_rev_1_0 (13.92 kg) fused into one body.  The 23-DoF rev_1_0 therefore has the same mass distribution at the zero pose,
now with the waist and the arms as real joints.  The legs are driven by the same 12-action policy; waist and arms are held by PD
(deploy_real/configs/g1.yaml), later moved by a scripted reach.

- g1_23dof_slam.xml: g1_23dof_rev_1_0.xml + the joint parameters of g1_12dof (armature 0.01, damping 0.001, friction loss 0.1:
  the rev file leaves them at 0, which would make the legs behave differently from what the policy was tested with) + the Mid-360
  and IMU sites + gyro / accelerometer.  The sites sit at the SAME pelvis-frame position as in g1_12dof_slam.xml so that every earlier
  result stays comparable (the URDF mounts them on torso_link, which is 4.4 cm above the pelvis frame: a known 4.4 cm discrepancy
  of the 12-DoF model, not corrected here).
- scene_arms_dock.xml: the open-floor dock scene with this body.
"""
import math
import re
from pathlib import Path

import numpy as np

from gen_model import EXTRINSIC_T, LIDAR_PITCH, LIDAR_POS, fmt, rot_y

HERE = Path(__file__).resolve().parent
SRC = Path("/home/kt/humanoid/unitree_rl_gym/resources/robots/g1_description/g1_23dof_rev_1_0.xml")
TORSO_OFFSET = np.array([-0.0039635, 0.0, 0.044])        # torso_link in the pelvis frame (waist at 0), from the URDF/MJCF


PAD_HALF = (0.015, 0.04, 0.004)        # invisible reference plane for IK / servo; its outer face is the plane through the four fingertips
TIP_R = 0.006                          # m, radius of a fingertip contact sphere
TIP_MU = 0.6                           # rubber fingertip on a plastic tote (0.5-0.8); varied at run time (CarryEnv.set_mu)
FINGERS_Z = ((-0.045, -0.026), (-0.026, -0.004), (-0.004, 0.020), (0.020, 0.042))      # hand frame: the four fingers of the mitten, bottom to top


def add_fingertips(text):
    """Contact geometry of the stock rubber hand against a flat tote side.  The mitten is rigid and its fingers curl 34 mm in front of the palm, so held flat
    against a wall it touches with its FOUR FINGERTIPS and nothing else (measured on the mesh; a palm laid flat on the tote, as this model had until
    2026-12-24, would have the fingers 24 mm inside it).  The tips are within +-1.3 mm of one plane, which the rubber takes up: four spheres on that plane,
    at the real tips' places.  `{side}_hand_pad` is that plane, an invisible reference for IK and servo that collides with nothing.  The mitten + forearm
    mesh itself collides with the rest of the world (its hull; against the tote the tips stand in for it)."""
    import tempfile
    import mujoco
    tmp = HERE / "_tmp_pads.xml"
    tmp.write_text(text)
    try:
        m = mujoco.MjModel.from_xml_path(str(tmp))
    finally:
        tmp.unlink()
    for side in ("left", "right"):
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_wrist_roll_rubber_hand")
        g = next(i for i in range(m.ngeom) if m.geom_bodyid[i] == b and m.geom_contype[i])
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
        Rgb = np.zeros(9)
        mujoco.mju_quat2Mat(Rgb, m.geom_quat[g])
        vb = m.geom_pos[g] + v @ Rgb.reshape(3, 3).T                    # hand body frame: x = forearm -> fingertips, y = left / right, z = up / down
        inw = -1.0 if side == "left" else 1.0                           # the left palm faces -y, the right palm +y at the zero pose
        tips = []
        for z0, z1 in FINGERS_Z:
            f = vb[(vb[:, 0] > 0.225) & (vb[:, 2] >= z0) & (vb[:, 2] < z1)]
            near = f[f[:, 1] * inw > (f[:, 1] * inw).max() - 0.0015]    # what a 1.5 mm squeeze of this finger alone would touch
            tips.append((near[:, 0].mean(), (f[:, 1] * inw).max() * inw, near[:, 2].mean()))
        tips = np.array(tips)
        k, y0 = np.polyfit(tips[:, 2], tips[:, 1], 1)                   # plane through the tips (the fingers' row is vertical: only its roll is defined)
        res = tips[:, 1] - (y0 + k * tips[:, 2])
        assert np.abs(res).max() < 0.002, res
        n_b = np.array([0.0, inw, -inw * k]) / math.hypot(1.0, k)       # inward normal of that plane
        l_b = np.array([1.0, 0.0, 0.0])
        R = np.stack([l_b, np.cross(n_b, l_b), n_b], axis=1)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, R.reshape(-1))
        zc = float(tips[:, 2].mean())
        face = np.array([tips[:, 0].mean(), y0 + k * zc, zc])
        new = (f'\n          <geom name="{side}_hand_pad" type="box" size="{fmt(PAD_HALF)}" pos="{fmt(face - n_b * PAD_HALF[2])}" quat="{fmt(quat)}" '
               f'contype="0" conaffinity="0" density="0" rgba="0 0 0 0"/>')
        for i, t in enumerate(tips):
            c = np.array([t[0], y0 + k * t[2], t[2]]) - n_b * TIP_R
            new += f'\n          <geom name="{side}_tip_{i}" type="sphere" size="{TIP_R}" pos="{fmt(c)}" contype="0" conaffinity="0" density="0" rgba="0.15 0.15 0.15 1"/>'
        pat = re.compile(rf'(<geom [^>]*?type="mesh" rgba="[^"]*" mesh="{side}_wrist_roll_rubber_hand"/>)')
        text, n = pat.subn(r'\1' + new, text, count=1)
        assert n == 1, f"{side} hand collision geom not found"
        print(f"  {side} fingertips [mm, hand frame]: {np.round(1000 * tips, 1).tolist()}  off their plane by {np.round(1000 * res, 1).tolist()}  plane roll {math.degrees(math.atan(k)):+.1f} deg")
    return text


def name_arm_hulls(text):
    """Names for the collision meshes of the hands (with the forearm) and the elbows, so that contact pairs can refer to them."""
    for side in ("left", "right"):
        for mesh, name in (("wrist_roll_rubber_hand", "hand_hull"), ("elbow_link", "elbow_hull")):
            text, n = re.subn(rf'<geom type="mesh" (rgba="[^"]*" mesh="{side}_{mesh}"/>)', rf'<geom name="{side}_{name}" type="mesh" \1', text)
            assert n == 1, (side, mesh, n)
    return text


def with_shelf_totes(scene):
    """The totes that already stand on level 1 of both racks are solid for the arms and for the carried tote.  They are static geoms moved at run time (random clutter), which
    MuJoCo's broadphase does not follow (its tree is built at compile time): explicit pairs are checked at the geoms' present places.  Until 2026-12-25 they were seen by
    the lidar and the camera but a hand went through them unnoticed.  A slot's hidden tote must be parked out of the way (arms_mission.shift_level1_clutter)."""
    ours = [f"{side}_{part}_hull" for side in ("left", "right") for part in ("hand", "elbow")] + ["carry_tote_geom"]
    pairs = "".join(f'    <pair name="shelf_{pre}{s}_{g}" geom1="{g}" geom2="{pre}tote_1_{s}" condim="3" friction="0.6 0.6 0.005 0.0001 0.0001"/>\n'
                    for pre in ("", "b_") for s in range(4) for g in ours)
    assert scene.count("  </contact>") == 1
    return scene.replace("  </contact>", pairs + "  </contact>")


def main():
    text = SRC.read_text()
    assert "<default" not in text
    text, n = re.subn(r'(<compiler [^>]*/>)', r'\1\n  <default>\n    <joint damping="0.001" armature="0.01" frictionloss="0.1"/>\n  </default>', text, count=1)
    assert n == 1
    assert f'<body name="torso_link" pos="{TORSO_OFFSET[0]:g} 0 {TORSO_OFFSET[2]:g}"' in text, "torso offset changed"

    imu_pelvis = LIDAR_POS - rot_y(LIDAR_PITCH) @ EXTRINSIC_T
    d435_pelvis = np.array([0.0576235, 0.01753, 0.42987])           # matches depth_camera.CameraSpec.mount_pos
    sites = (f'\n        <site name="mid360" pos="{fmt(LIDAR_POS - TORSO_OFFSET)}" euler="0 {LIDAR_PITCH:.9g} 0" size="0.01"/>'
             f'\n        <site name="mid360_imu" pos="{fmt(imu_pelvis - TORSO_OFFSET)}" euler="0 {LIDAR_PITCH:.9g} 0" size="0.01"/>'
             f'\n        <camera name="d435_rgb" pos="{fmt(d435_pelvis - TORSO_OFFSET)}" xyaxes="0 -1 0 0.342020 0 0.939693" fovy="58"/>')
    text, n = re.subn(r'(<joint name="waist_yaw_joint"[^>]*/>)', r"\1" + sites, text, count=1)
    assert n == 1, "waist_yaw_joint not found"
    text, n = re.subn(r"\s*<!-- setup scene -->.*?</worldbody>", "", text, count=1, flags=re.S)    # the file's own floor / sky / light: the scene brings its own
    assert n == 1 and "groundplane" not in text
    text = text.replace("</mujoco>", """
  <sensor>
    <gyro name="mid360_gyro" site="mid360_imu" noise="5e-4"/>
    <accelerometer name="mid360_acc" site="mid360_imu" noise="1e-2"/>
  </sensor>
</mujoco>""")
    text = name_arm_hulls(add_fingertips(text))
    (HERE / "g1_23dof_slam.xml").write_text(text)

    scene = (HERE / "scene_dock.xml").read_text()
    scene = scene.replace("g1_12dof_slam.xml", "g1_23dof_slam.xml").replace("g1 dock scene", "g1 arms dock scene")
    (HERE / "scene_arms_dock.xml").write_text(scene)
    # the same floor plus a tote that is a real free body (3 kg, rubber-on-plastic friction): held by the hands' friction, nothing else
    th = (0.15, 0.20, 0.10)
    tote = (f'    <body name="carry_tote" pos="3 3 {th[2]}" gravcomp="1">\n      <freejoint name="carry_tote_free"/>\n'
            f'      <geom name="carry_tote_geom" type="box" size="{fmt(th)}" mass="3.0" friction="1.2 0.01 0.001" contype="3" conaffinity="3" rgba="0.95 0.6 0.1 1"/>\n    </body>\n')
    tscene = scene.replace("g1 arms dock scene", "g1 arms tote scene").replace("  </worldbody>", tote + "  </worldbody>")
    # The tote is held by friction only (no weld, no equality constraint anywhere): 4 + 4 fingertips pressed on its sides by the arm torques (arm_reach.grasp).
    # The hand mesh is a convex hull that fills the hollow behind the fingers, so against the tote it is replaced by the fingertip pairs.
    # solimp / solref: the rubber gives ~1 mm under the squeeze, so all four fingers stay loaded (rigid tips left the middle two in the air half of the time and
    # the tote turned between the hands).  solreffriction as fast as the time step allows: friction in MuJoCo is a damper, not a lock.
    excl = "".join(f'    <exclude body1="carry_tote" body2="{s}_wrist_roll_rubber_hand"/>\n' for s in ("left", "right"))
    tips = "".join(f'    <pair name="grip_{s}_{i}" geom1="{s}_tip_{i}" geom2="carry_tote_geom" condim="3" friction="{TIP_MU} {TIP_MU} 0.005 0.0001 0.0001" '
                   f'solref="0.02 1" solreffriction="0.005 1" solimp="0.9 0.9 0.001"/>\n' for s in ("left", "right") for i in range(4))
    # elliptic cones with a high impratio (MuJoCo's advice for grasping): with the default pyramidal cone / impratio 1 a load well inside the friction limit
    # sank 0.7 mm/s, a solver artefact.  Converged: 100 and 300 give the same slip while walking (mu 0.6: 8 mm in 100 s; mu 0.4: dropped after 90 s).
    tscene = tscene.replace("</mujoco>", f'  <option cone="elliptic" impratio="100"/>\n  <contact>\n{excl}{tips}  </contact>\n</mujoco>')
    (HERE / "scene_arms_tote.xml").write_text(tscene)
    # Physical rack for arm manipulation: open 2.4 m bay (drop center post y=0 that leaves only 7 cm for a 9 cm hand,
    # and drop level-0 knee beam z=0.45 so the robot can stand close).  Level-1 board sits at z_top = layout.ARMS_Z_TOP (within the
    # 12-DoF policy's carry envelope) and has REAL collision (contype/conaffinity=3) with both robot and tote.
    import layout
    import station
    import gen_model

    def physical_rack_xml(prefix="", pose=None):
        lines = []
        for line in station.xml(prefix=prefix, pose=pose, tote_half=layout.TOTE_HALF).split("\n"):
            if any(skip in line for skip in (f'name="{prefix}rack_post_1"', f'name="{prefix}rack_beam_0"', f'name="{prefix}rack_board_0"')):
                continue
            if f'name="{prefix}rack_beam_1"' in line:
                line = line.replace(' 0.95"', f' {layout.ARMS_Z_TOP - 0.045:g}"')
            elif f'name="{prefix}rack_board_1"' in line:
                line = line.replace(' 0.985"', f' {layout.ARMS_Z_TOP - 0.01:g}"')
            if f'name="{prefix}rack_' in line:
                line = line.replace('contype="0" conaffinity="0"', 'contype="3" conaffinity="3"')
            lines.append(line)
        # The strip that carries the rear tags: a plate on two brackets at the back of the level-1 board (solid, like the rest of the rack)
        z, zt = layout.TAG_RAIL_Z, layout.ARMS_Z_TOP
        ind = "      " if pose is not None else "    "
        rail = [f'{ind}<geom name="{prefix}rack_rail" type="box" pos="{layout.TAG_RAIL_X + 0.011:g} 0 {z:g}" size="0.01 1.17 0.08" rgba="0.9 0.5 0.1 1" contype="3" conaffinity="3"/>']
        rail += [f'{ind}<geom name="{prefix}rack_rail_foot_{k}" type="box" pos="{layout.TAG_RAIL_X + 0.011:g} {y:g} {(zt + z) / 2:g}" size="0.01 0.02 {(z - zt) / 2:g}" rgba="0.9 0.5 0.1 1" contype="3" conaffinity="3"/>'
                 for k, y in enumerate((-1.14, 1.14))]
        end = len(lines) - 1 if pose is not None else len(lines)             # inside the station's body
        lines[end:end] = rail
        return "\n".join(lines)

    # Generate 8 AprilTag 36h11 textures: IDs 0..3 for Rack B (place) and IDs 10..13 for Rack A (pick).
    # 10x10 cm plaques (8x8 cm active tag + 1 cm white quiet zone) flush on the front face of level-1 beam.
    import cv2
    tag_dir = HERE / "tags"
    tag_dir.mkdir(exist_ok=True)
    adict = cv2.aruco.Dictionary_get(cv2.aruco.DICT_APRILTAG_36h11)
    tag_assets, tag_geoms_a, tag_geoms_b = [], [], []
    for prefix, id_base, geom_list in (("a", 10, tag_geoms_a), ("b", 0, tag_geoms_b)):
        for s, sy in enumerate(layout.SLOT_Y):
            tid = id_base + s
            marker = cv2.aruco.drawMarker(adict, tid, 200)
            canvas = np.full((250, 250), 255, dtype=np.uint8)
            canvas[25:225, 25:225] = marker
            cv2.imwrite(str(tag_dir / f"tag36h11_{tid}.png"), canvas)
            tag_assets.append(f'    <texture name="tex_tag_{tid}" type="2d" file="tags/tag36h11_{tid}.png"/>')
            tag_assets.append(f'    <material name="mat_tag_{tid}" texture="tex_tag_{tid}" texrepeat="1 1" reflectance="0.0" specular="0.0"/>')
            # local +x = -y_rack (right), local +y = +z_rack (up), local +z = -x_rack (outward toward robot)
            geom_list.append(f'      <geom name="{prefix}_tag_{s}" type="box" pos="0.528 {sy:g} {layout.ARMS_Z_TOP - 0.045:g}" xyaxes="0 -1 0 0 0 1" size="0.05 0.05 0.001" '
                             f'material="mat_tag_{tid}" contype="0" conaffinity="0"/>')

    # ... and IDs 20..27 / 30..37 (12 cm, on 15 cm plaques) on the strip at the back of the board
    for st, prefix, geom_list in (("A", "a", tag_geoms_a), ("B", "b", tag_geoms_b)):
        for s, sy in enumerate(layout.TAG_RAIL_Y):
            tid = layout.TAG_RAIL_ID[st] + s
            canvas = np.full((250, 250), 255, dtype=np.uint8)
            canvas[25:225, 25:225] = cv2.aruco.drawMarker(adict, tid, 200)
            cv2.imwrite(str(tag_dir / f"tag36h11_{tid}.png"), canvas)
            tag_assets.append(f'    <texture name="tex_tag_{tid}" type="2d" file="tags/tag36h11_{tid}.png"/>')
            tag_assets.append(f'    <material name="mat_tag_{tid}" texture="tex_tag_{tid}" texrepeat="1 1" reflectance="0.0" specular="0.0"/>')
            geom_list.append(f'      <geom name="{prefix}_rtag_{s}" type="box" pos="{layout.TAG_RAIL_X:g} {sy:g} {layout.TAG_RAIL_Z:g}" xyaxes="0 -1 0 0 0 1" size="0.075 0.075 0.001" '
                             f'material="mat_tag_{tid}" contype="0" conaffinity="0"/>')

    def make_warehouse_textures(tex_dir):
        """Generate crisp procedural industrial warehouse PNG textures (no external downloads)."""
        tex_dir.mkdir(exist_ok=True)
        rng = np.random.default_rng(42)

        # 1. Poured concrete floor with subtle aggregate grain + faint expansion joints
        H = 512
        base = np.full((H, H, 3), [148, 152, 156], dtype=np.float32)
        low = cv2.GaussianBlur(rng.normal(0, 14, (H // 4, H // 4)).astype(np.float32), (9, 9), 2.5)
        low = cv2.resize(low, (H, H), interpolation=cv2.INTER_LINEAR)
        fine = rng.normal(0, 5, (H, H)).astype(np.float32)
        fl = np.clip(base + (low + fine)[..., None], 0, 255).astype(np.uint8)
        fl[0:3, :] = (fl[0:3, :] * 0.72).astype(np.uint8)
        fl[:, 0:3] = (fl[:, 0:3] * 0.72).astype(np.uint8)
        cv2.imwrite(str(tex_dir / "concrete_floor.png"), cv2.cvtColor(fl, cv2.COLOR_RGB2BGR))

        # 2. Corrugated cardboard box with packing tape + white shipping label & barcode
        S = 256
        cb = np.full((S, S, 3), [176, 138, 92], dtype=np.float32)
        grain = rng.normal(0, 6, (S, S)).astype(np.float32)
        streaks = np.repeat(rng.normal(0, 4, (S, 1)).astype(np.float32), S, axis=1)
        cb = np.clip(cb + (grain + streaks)[..., None], 0, 255).astype(np.uint8)
        cb[S // 2 - 12:S // 2 + 12, :] = np.clip(cb[S // 2 - 12:S // 2 + 12, :].astype(int) - 22, 0, 255).astype(np.uint8)
        cb[34:96, 148:232] = [240, 240, 236]
        for bx in range(158, 222, 4):
            w = 2 if (bx // 4) % 3 else 1
            cb[66:88, bx:bx + w] = [25, 25, 25]
        cb[44:50, 158:214] = [60, 60, 60]
        cb[54:58, 158:196] = [90, 90, 90]
        cv2.imwrite(str(tex_dir / "cardboard_box.png"), cv2.cvtColor(cb, cv2.COLOR_RGB2BGR))

        # 3. Industrial yellow/amber logistics tote with molded structural ribs + white label
        tt = np.full((S, S, 3), [228, 156, 28], dtype=np.float32)
        tt = np.clip(tt + rng.normal(0, 3, (S, S, 1)), 0, 255).astype(np.uint8)
        tt[0:18, :] = [196, 132, 22]
        tt[-16:, :] = [196, 132, 22]
        for rx in range(28, S - 20, 32):
            tt[22:S - 20, rx:rx + 6] = [204, 138, 24]
            tt[22:S - 20, rx + 6:rx + 9] = [242, 174, 42]
        tt[40:92, 150:228] = [245, 245, 242]
        for bx in range(158, 220, 4):
            tt[66:84, bx:bx + 2] = [25, 25, 25]
        cv2.imwrite(str(tex_dir / "tote_yellow.png"), cv2.cvtColor(tt, cv2.COLOR_RGB2BGR))

        # 4. Wooden Euro-pallet slats & plywood shelf decking
        wd = np.full((S, S, 3), [168, 126, 76], dtype=np.float32)
        wg = np.repeat(rng.normal(0, 9, (1, S)).astype(np.float32), S, axis=0)
        wd = np.clip(wd + (wg + rng.normal(0, 4, (S, S)))[..., None], 0, 255).astype(np.uint8)
        for sy in range(0, S, 42):
            wd[sy:sy + 4, :] = [78, 56, 34]
        cv2.imwrite(str(tex_dir / "wood_slats.png"), cv2.cvtColor(wd, cv2.COLOR_RGB2BGR))

        # 5. Diagonal yellow-black hazard stripes for structural column bumpers
        yy, xx = np.mgrid[0:S, 0:S]
        stripe = (((xx + yy) // 24) % 2) == 0
        hz = np.where(stripe[..., None], np.array([235, 185, 20], np.uint8), np.array([32, 34, 38], np.uint8))
        cv2.imwrite(str(tex_dir / "hazard_stripe.png"), cv2.cvtColor(hz, cv2.COLOR_RGB2BGR))

        # 6. Light industrial concrete wall panels
        wl = np.full((S, S, 3), [192, 196, 200], dtype=np.float32)
        wl = np.clip(wl + rng.normal(0, 5, (S, S, 1)), 0, 255).astype(np.uint8)
        wl[:, 0:2] = [155, 160, 165]
        wl[0:2, :] = [155, 160, 165]
        cv2.imwrite(str(tex_dir / "concrete_wall.png"), cv2.cvtColor(wl, cv2.COLOR_RGB2BGR))

        return [
            '    <texture name="tex_concrete" type="2d" file="textures/concrete_floor.png"/>',
            '    <material name="mat_concrete" texture="tex_concrete" texuniform="true" texrepeat="1 1" reflectance="0.06" specular="0.15"/>',
            '    <texture name="tex_cardboard" type="2d" file="textures/cardboard_box.png"/>',
            '    <material name="mat_cardboard" texture="tex_cardboard" texrepeat="1 1" reflectance="0.02" specular="0.05"/>',
            '    <texture name="tex_tote" type="2d" file="textures/tote_yellow.png"/>',
            '    <material name="mat_tote" texture="tex_tote" texrepeat="1 1" reflectance="0.05" specular="0.25"/>',
            '    <texture name="tex_wood" type="2d" file="textures/wood_slats.png"/>',
            '    <material name="mat_wood" texture="tex_wood" texuniform="true" texrepeat="1 1" reflectance="0.02" specular="0.05"/>',
            '    <texture name="tex_hazard" type="2d" file="textures/hazard_stripe.png"/>',
            '    <material name="mat_hazard" texture="tex_hazard" texrepeat="3 2" reflectance="0.03" specular="0.1"/>',
            '    <texture name="tex_wall" type="2d" file="textures/concrete_wall.png"/>',
            '    <material name="mat_wall" texture="tex_wall" texuniform="true" texrepeat="1 1" reflectance="0.02" specular="0.05"/>',
        ]

    wh_assets = make_warehouse_textures(HERE / "textures")

    def warehouse_decor_xml():
        """Realistic industrial warehouse visuals (all contype=0 overlays: floor lanes, dock zones, dado wall bands,
        ceiling LED fixtures, hazard-striped column bumpers, industrial machines, wooden pallet bases)."""
        G = []
        # Yellow safety aisle lines along the main 12 m corridor + dock zone frames at A and B
        G.append('    <geom name="dec_lane_n" type="box" pos="-6.8 1.55 0.001" size="5.2 0.045 0.001" rgba="0.95 0.78 0.10 1" contype="0" conaffinity="0"/>')
        G.append('    <geom name="dec_lane_s" type="box" pos="-6.8 -1.55 0.001" size="5.2 0.045 0.001" rgba="0.95 0.78 0.10 1" contype="0" conaffinity="0"/>')
        G.append('    <geom name="dec_zone_a" type="box" pos="-0.35 0.0 0.001" size="0.75 1.25 0.001" rgba="0.22 0.52 0.36 0.40" contype="0" conaffinity="0"/>')
        G.append('    <geom name="dec_zone_b" type="box" pos="-13.35 -3.0 0.001" size="0.75 1.25 0.001" rgba="0.22 0.44 0.62 0.40" contype="0" conaffinity="0"/>')
        # Subtle safety dado stripe along the lower walls (north, south, east, west)
        G.append('    <geom name="dec_dado_n" type="box" pos="-6.85 5.18 0.55" size="8.6 0.01 0.55" rgba="0.34 0.37 0.40 1" contype="0" conaffinity="0"/>')
        G.append('    <geom name="dec_dado_s" type="box" pos="-6.85 -5.18 0.55" size="8.6 0.01 0.55" rgba="0.34 0.37 0.40 1" contype="0" conaffinity="0"/>')
        G.append('    <geom name="dec_dado_e" type="box" pos="1.78 0.0 0.55" size="0.01 5.18 0.55" rgba="0.34 0.37 0.40 1" contype="0" conaffinity="0"/>')
        G.append('    <geom name="dec_dado_w" type="box" pos="-15.48 0.0 0.55" size="0.01 5.18 0.55" rgba="0.34 0.37 0.40 1" contype="0" conaffinity="0"/>')
        # Ceiling LED light fixtures + extra point lights for natural industrial illumination
        for lx in (-12.5, -8.0, -3.5, 0.2):
            for ly in (-2.5, 2.5):
                G.append(f'    <geom name="dec_led_{lx:g}_{ly:g}" type="box" pos="{lx} {ly} 3.16" size="0.75 0.14 0.02" rgba="0.98 0.99 1.0 1" contype="0" conaffinity="0"/>')
        G.append('    <light pos="-12.5 -2.5 3.0" dir="0 0 -1" diffuse="0.45 0.45 0.45" specular="0.15 0.15 0.15" directional="false"/>')
        G.append('    <light pos="-6.5 0.0 3.0" dir="0 0 -1" diffuse="0.45 0.45 0.45" specular="0.15 0.15 0.15" directional="false"/>')
        G.append('    <light pos="-1.0 0.0 3.0" dir="0 0 -1" diffuse="0.45 0.45 0.45" specular="0.15 0.15 0.15" directional="false"/>')
        # Structural column hazard bumpers, industrial machine details, wooden Euro-pallets
        for name, kind, cx, cy, size, hh, _ in layout.OBSTACLES:
            if kind == "cyl":
                r = size[0] + 0.008
                G.append(f'    <geom name="dec_bump_{name}" type="cylinder" pos="{cx} {cy} 0.45" size="{r:.3f} 0.45" material="mat_hazard" contype="0" conaffinity="0"/>')
            elif "machine" in name:
                hx, hy = size
                G.append(f'    <geom name="dec_base_{name}" type="box" pos="{cx} {cy} 0.06" size="{hx + 0.02:.3f} {hy + 0.02:.3f} 0.06" rgba="0.22 0.24 0.27 1" contype="0" conaffinity="0"/>')
                G.append(f'    <geom name="dec_panel_{name}" type="box" pos="{cx} {cy} {hh * 1.15:.2f}" size="{hx + 0.005:.3f} {hy * 0.45:.3f} 0.22" rgba="0.18 0.22 0.28 1" contype="0" conaffinity="0"/>')
                G.append(f'    <geom name="dec_pole_{name}" type="cylinder" pos="{cx + hx - 0.1:.2f} {cy + hy - 0.1:.2f} {2 * hh + 0.18:.2f}" size="0.015 0.18" rgba="0.75 0.77 0.80 1" contype="0" conaffinity="0"/>')
                G.append(f'    <geom name="dec_beacon_{name}" type="cylinder" pos="{cx + hx - 0.1:.2f} {cy + hy - 0.1:.2f} {2 * hh + 0.39:.2f}" size="0.032 0.045" rgba="0.15 0.85 0.35 1" contype="0" conaffinity="0"/>')
            elif "pallet" in name:
                hx, hy = size
                G.append(f'    <geom name="dec_wood_{name}" type="box" pos="{cx} {cy} 0.075" size="{hx + 0.01:.3f} {hy + 0.01:.3f} 0.075" material="mat_wood" contype="0" conaffinity="0"/>')
        return "\n".join(G)

    rack_a = physical_rack_xml() + "\n" + "\n".join(tag_geoms_a)
    rack_b = physical_rack_xml(prefix="b_", pose=layout.STATIONS["B"])
    rack_b = rack_b.replace("    </body>", "\n".join(tag_geoms_b) + "\n    </body>")
    support = ('    <body name="pick_support_body" mocap="true" pos="5 5 -1">\n'
               '      <geom name="pick_support" type="box" size="0.15 0.20 0.005" contype="2" conaffinity="2" rgba="0.6 0.6 0.6 1"/>\n    </body>')   # kept for PickEnv compatibility
    (HERE / "scene_arms_rack.xml").write_text(tscene.replace("  </worldbody>", rack_a + "\n" + support + "\n  </worldbody>").replace("  </asset>", "\n".join(t for t in tag_assets if re.search(r"tag_(1|3)\d\D", t)) + "\n  </asset>").replace("g1 arms tote scene", "g1 arms rack scene"))
    # Full warehouse mission scene with 23-DoF robot + physical carry_tote + physical racks A & B at z_top = layout.ARMS_Z_TOP + AprilTags on BOTH racks + realistic PBR-style textures
    arm_mission, _ = gen_model.mission_scene(tscene, rack_a, rack_b, extra_xml=support + "\n" + warehouse_decor_xml(), scene_name="arms mission")
    arm_mission = arm_mission.replace("  </asset>", "\n".join(tag_assets + wh_assets) + "\n  </asset>")
    arm_mission = arm_mission.replace('material="groundplane"', 'material="mat_concrete"')
    arm_mission = arm_mission.replace('name="carry_tote_geom" type="box" size="0.15 0.2 0.1" mass="3.0" friction="1.2 0.01 0.001" contype="3" conaffinity="3" rgba="0.95 0.6 0.1 1"',
                                      'name="carry_tote_geom" type="box" size="0.15 0.2 0.1" mass="3.0" friction="1.2 0.01 0.001" contype="3" conaffinity="3" material="mat_tote"')
    # Apply cardboard texture to pallet stacks & shelf clutter totes, plywood decking to shelf boards, concrete texture to walls
    arm_mission = re.sub(r'(name="wh_pallets_[^"]*"[^>]*?)rgba="[^"]*"', r'\1material="mat_cardboard"', arm_mission)
    arm_mission = re.sub(r'(name="(?:b_)?tote_[^"]*"[^>]*?)rgba="[^"]*"', r'\1material="mat_cardboard"', arm_mission)
    arm_mission = re.sub(r'(name="(?:b_)?rack_board_[^"]*"[^>]*?)rgba="[^"]*"', r'\1material="mat_wood"', arm_mission)
    arm_mission = re.sub(r'(name="wh_wall_[^"]*"[^>]*?)rgba="[^"]*"', r'\1material="mat_wall"', arm_mission)
    arm_mission = arm_mission.replace('<global azimuth="-130" elevation="-30"/>', '<global azimuth="-130" elevation="-30" offwidth="848" offheight="480"/>')
    (HERE / "scene_arms_mission.xml").write_text(with_shelf_totes(arm_mission))

    # Multi-room / multi-zone warehouse scene (Room 1 Storage -> Doorway 1 -> Transfer Hallway -> Doorway 2 -> Room 2 Packing)
    import layout_multiroom as LMR
    R = LMR.ROOM
    cx, cy = (R["x0"] + R["x1"]) / 2, (R["y0"] + R["y1"]) / 2
    lx, ly, H = R["x1"] - R["x0"], R["y1"] - R["y0"], R["H"]
    mr_geoms = [
        f'    <geom name="wh_wall_w" type="box" pos="{R["x0"] - 0.1:g} {cy:g} {H / 2:g}" size="0.1 {ly / 2 + 0.2:g} {H / 2:g}" material="mat_wall"/>',
        f'    <geom name="wh_wall_e" type="box" pos="{R["x1"] + 0.1:g} {cy:g} {H / 2:g}" size="0.1 {ly / 2 + 0.2:g} {H / 2:g}" material="mat_wall"/>',
        f'    <geom name="wh_wall_s" type="box" pos="{cx:g} {R["y0"] - 0.1:g} {H / 2:g}" size="{lx / 2 + 0.2:g} 0.1 {H / 2:g}" material="mat_wall"/>',
        f'    <geom name="wh_wall_n" type="box" pos="{cx:g} {R["y1"] + 0.1:g} {H / 2:g}" size="{lx / 2 + 0.2:g} 0.1 {H / 2:g}" material="mat_wall"/>',
        f'    <geom name="wh_ceiling" type="box" pos="{cx:g} {cy:g} {H + 0.05:g}" size="{lx / 2 + 0.2:g} {ly / 2 + 0.2:g} 0.05" rgba="0.82 0.84 0.86 1"/>',
    ]
    for name, kind, ox, oy, size, hh, rgba in LMR.OBSTACLES:
        if kind == "cyl":
            mr_geoms.append(f'    <geom name="{name}" type="cylinder" pos="{ox:g} {oy:g} {hh:g}" size="{size[0]:g} {hh:g}" rgba="{rgba}"/>')
            mr_geoms.append(f'    <geom name="dec_bump_{name}" type="cylinder" pos="{ox:g} {oy:g} 0.45" size="{size[0] + 0.008:.3f} 0.45" material="mat_hazard" contype="0" conaffinity="0"/>')
        else:
            hx, hy = size
            if name.startswith("wh_part_"):
                mr_geoms.append(f'    <geom name="{name}" type="box" pos="{ox:g} {oy:g} {hh:g}" size="{hx:g} {hy:g} {hh:g}" material="mat_wall"/>')
            elif "pallets" in name:
                mr_geoms.append(f'    <geom name="{name}" type="box" pos="{ox:g} {oy:g} {hh:g}" size="{hx:g} {hy:g} {hh:g}" material="mat_cardboard"/>')
                mr_geoms.append(f'    <geom name="dec_wood_{name}" type="box" pos="{ox:g} {oy:g} 0.075" size="{hx + 0.01:.3f} {hy + 0.01:.3f} 0.075" material="mat_wood" contype="0" conaffinity="0"/>')
            else:
                mr_geoms.append(f'    <geom name="{name}" type="box" pos="{ox:g} {oy:g} {hh:g}" size="{hx:g} {hy:g} {hh:g}" rgba="{rgba}"/>')
                if "machine" in name:
                    mr_geoms.append(f'    <geom name="dec_base_{name}" type="box" pos="{ox:g} {oy:g} 0.06" size="{hx + 0.02:.3f} {hy + 0.02:.3f} 0.06" rgba="0.22 0.24 0.27 1" contype="0" conaffinity="0"/>')
                    mr_geoms.append(f'    <geom name="dec_panel_{name}" type="box" pos="{ox:g} {oy:g} {hh * 1.15:.2f}" size="{hx + 0.005:.3f} {hy * 0.45:.3f} 0.22" rgba="0.18 0.22 0.28 1" contype="0" conaffinity="0"/>')
                    mr_geoms.append(f'    <geom name="dec_pole_{name}" type="cylinder" pos="{ox + hx - 0.1:.2f} {oy + hy - 0.1:.2f} {2 * hh + 0.18:.2f}" size="0.015 0.18" rgba="0.75 0.77 0.80 1" contype="0" conaffinity="0"/>')
                    mr_geoms.append(f'    <geom name="dec_beacon_{name}" type="cylinder" pos="{ox + hx - 0.1:.2f} {oy + hy - 0.1:.2f} {2 * hh + 0.39:.2f}" size="0.032 0.045" rgba="0.15 0.85 0.35 1" contype="0" conaffinity="0"/>')

    # Framed doorways (real overhead lintels seen by LiDAR + hazard-striped jambs + floor threshold plates)
    for dname, dx, dy, dw, dh in LMR.DOORWAYS:
        lh = (H - dh) / 2
        mr_geoms.append(f'    <geom name="wh_part_lintel_{dname}" type="box" pos="{dx:g} {dy:g} {dh + lh:g}" size="0.12 {dw / 2 + 0.02:g} {lh:g}" material="mat_wall"/>')
        for sgn, tag in ((-1, "s"), (1, "n")):
            mr_geoms.append(f'    <geom name="dec_{dname}_jamb_{tag}" type="box" pos="{dx:g} {dy + sgn * (dw / 2 - 0.025):g} {dh / 2:g}" size="0.135 0.03 {dh / 2:g}" material="mat_hazard" contype="0" conaffinity="0"/>')
        mr_geoms.append(f'    <geom name="dec_{dname}_header" type="box" pos="{dx:g} {dy:g} {dh - 0.03:g}" size="0.14 {dw / 2:g} 0.035" rgba="0.92 0.72 0.12 1" contype="0" conaffinity="0"/>')
        mr_geoms.append(f'    <geom name="dec_{dname}_thresh" type="box" pos="{dx:g} {dy:g} 0.0015" size="0.22 {dw / 2:g} 0.0015" rgba="0.30 0.33 0.36 1" contype="0" conaffinity="0"/>')

    # Distinct room floor overlays, safety aisle lines, dock zones & future Phase-2 Freight Elevator bay on west wall
    mr_geoms += [
        # Room 2 (Packing & Dispatch) subtle blue-slate epoxy floor tint to distinguish zones visually
        '    <geom name="dec_floor_room2" type="box" pos="-1.9 8.0 0.0008" size="3.78 3.38 0.0008" rgba="0.26 0.42 0.58 0.18" contype="0" conaffinity="0"/>',
        # Dock zones at Rack A (green) and Rack B (blue)
        '    <geom name="dec_zone_a" type="box" pos="-0.35 0.0 0.0015" size="0.75 1.25 0.0015" rgba="0.20 0.56 0.34 0.38" contype="0" conaffinity="0"/>',
        '    <geom name="dec_zone_b" type="box" pos="-0.35 8.2 0.0015" size="0.75 1.25 0.0015" rgba="0.20 0.46 0.68 0.38" contype="0" conaffinity="0"/>',
        # Yellow safety corridor markings: Transfer Hallway (north-south lane) + Room 2 approach lane
        '    <geom name="dec_lane_hall_w" type="box" pos="-9.4 5.1 0.0015" size="0.045 3.6 0.0015" rgba="0.95 0.78 0.10 1" contype="0" conaffinity="0"/>',
        '    <geom name="dec_lane_hall_e" type="box" pos="-6.9 5.1 0.0015" size="0.045 2.0 0.0015" rgba="0.95 0.78 0.10 1" contype="0" conaffinity="0"/>',
        '    <geom name="dec_lane_r2_n" type="box" pos="-3.4 9.25 0.0015" size="2.2 0.045 0.0015" rgba="0.95 0.78 0.10 1" contype="0" conaffinity="0"/>',
        '    <geom name="dec_lane_r2_s" type="box" pos="-3.4 7.15 0.0015" size="2.2 0.045 0.0015" rgba="0.95 0.78 0.10 1" contype="0" conaffinity="0"/>',
        # Future Freight Elevator bay (west wall of Transfer Hallway at y = 5.0) — ready for Phase 2!
        '    <geom name="dec_elev_frame_l" type="box" pos="-11.46 3.78 1.25" size="0.05 0.08 1.25" rgba="0.24 0.27 0.31 1" contype="0" conaffinity="0"/>',
        '    <geom name="dec_elev_frame_r" type="box" pos="-11.46 6.22 1.25" size="0.05 0.08 1.25" rgba="0.24 0.27 0.31 1" contype="0" conaffinity="0"/>',
        '    <geom name="dec_elev_header" type="box" pos="-11.46 5.0 2.55" size="0.05 1.30 0.12" rgba="0.24 0.27 0.31 1" contype="0" conaffinity="0"/>',
        '    <geom name="dec_elev_door_l" type="box" pos="-11.48 4.44 1.20" size="0.02 0.55 1.20" rgba="0.54 0.58 0.62 1" contype="0" conaffinity="0"/>',
        '    <geom name="dec_elev_door_r" type="box" pos="-11.48 5.56 1.20" size="0.02 0.55 1.20" rgba="0.54 0.58 0.62 1" contype="0" conaffinity="0"/>',
        '    <geom name="dec_elev_sign" type="box" pos="-11.44 5.0 2.55" size="0.02 0.32 0.07" rgba="0.12 0.78 0.38 1" contype="0" conaffinity="0"/>',
        '    <geom name="dec_elev_zone" type="box" pos="-10.85 5.0 0.0015" size="0.55 1.15 0.0015" rgba="0.92 0.72 0.12 0.24" contype="0" conaffinity="0"/>',
        # Ceiling LED fixtures + distributed lighting across Room 1, Transfer Hallway, and Room 2
        '    <light pos="-2.0 0.0 3.0" dir="0 0 -1" diffuse="0.45 0.45 0.45" specular="0.15 0.15 0.15" directional="false"/>',
        '    <light pos="-8.5 3.5 3.0" dir="0 0 -1" diffuse="0.45 0.45 0.45" specular="0.15 0.15 0.15" directional="false"/>',
        '    <light pos="-8.5 8.5 3.0" dir="0 0 -1" diffuse="0.40 0.40 0.40" specular="0.15 0.15 0.15" directional="false"/>',
        '    <light pos="-2.0 8.2 3.0" dir="0 0 -1" diffuse="0.48 0.48 0.48" specular="0.15 0.15 0.15" directional="false"/>',
    ]
    for lx, ly_led in ((-2.0, -1.5), (-2.0, 2.0), (-8.5, 0.5), (-8.5, 5.0), (-8.5, 9.0), (-2.0, 6.8), (-2.0, 9.6)):
        mr_geoms.append(f'    <geom name="dec_led_{lx:g}_{ly_led:g}" type="box" pos="{lx} {ly_led} 3.16" size="0.75 0.14 0.02" rgba="0.98 0.99 1.0 1" contype="0" conaffinity="0"/>')

    rack_b_mr = physical_rack_xml(prefix="b_", pose=LMR.STATIONS["B"])
    rack_b_mr = rack_b_mr.replace("    </body>", "\n".join(tag_geoms_b) + "\n    </body>")
    dyn_actors = """    <body name="dyn_worker_1" mocap="true" pos="0 0 -5">
      <geom name="dyn_w1_legs" type="cylinder" pos="0 0 0.45" size="0.18 0.45" contype="3" conaffinity="3" rgba="0.18 0.24 0.34 1"/>
      <geom name="dyn_w1_vest" type="cylinder" pos="0 0 1.15" size="0.22 0.28" contype="3" conaffinity="3" rgba="0.95 0.65 0.08 1"/>
      <geom name="dyn_w1_head" type="sphere" pos="0 0 1.58" size="0.13" contype="3" conaffinity="3" rgba="0.92 0.80 0.68 1"/>
      <geom name="dyn_w1_hat" type="cylinder" pos="0 0 1.69" size="0.14 0.045" contype="0" conaffinity="0" rgba="0.95 0.85 0.10 1"/>
    </body>
    <body name="dyn_cart_1" mocap="true" pos="0 0 -5">
      <geom name="dyn_c1_base" type="box" pos="0 0 0.22" size="0.34 0.25 0.22" contype="3" conaffinity="3" rgba="0.24 0.28 0.34 1"/>
      <geom name="dyn_c1_box" type="box" pos="0 0 0.66" size="0.26 0.22 0.22" contype="3" conaffinity="3" material="mat_cardboard"/>
      <geom name="dyn_c1_beacon" type="cylinder" pos="0.22 0 0.96" size="0.04 0.06" contype="0" conaffinity="0" rgba="0.95 0.25 0.15 1"/>
    </body>
    <body name="unmapped_block_1" mocap="true" pos="0 0 -5">
      <geom name="ub1_wood" type="box" pos="0 0 0.08" size="0.46 0.61 0.08" contype="3" conaffinity="3" material="mat_wood"/>
      <geom name="ub1_crate" type="box" pos="0 0 0.68" size="0.45 0.60 0.52" contype="3" conaffinity="3" material="mat_hazard"/>
      <geom name="ub1_top" type="box" pos="0 0 1.32" size="0.38 0.50 0.12" contype="3" conaffinity="3" material="mat_cardboard"/>
    </body>
    <body name="unmapped_block_2" mocap="true" pos="0 0 -5">
      <geom name="ub2_wood" type="box" pos="0 0 0.08" size="0.41 0.51 0.08" contype="3" conaffinity="3" material="mat_wood"/>
      <geom name="ub2_crate" type="box" pos="0 0 0.68" size="0.40 0.50 0.52" contype="3" conaffinity="3" material="mat_hazard"/>
      <geom name="ub2_top" type="box" pos="0 0 1.32" size="0.34 0.42 0.12" contype="3" conaffinity="3" material="mat_cardboard"/>
    </body>"""
    mr_scene = tscene.replace("g1 arms tote scene", "g1 arms multiroom scene")
    mr_scene = mr_scene.replace('<statistic center="0 0 0.8" extent="3"/>', f'<statistic center="{cx:g} {cy:g} 1" extent="14"/>')
    mr_scene = mr_scene.replace("  </asset>", "\n".join(tag_assets + wh_assets) + "\n  </asset>")
    mr_scene = mr_scene.replace('material="groundplane"', 'material="mat_concrete"')
    mr_scene = mr_scene.replace('name="carry_tote_geom" type="box" size="0.15 0.2 0.1" mass="3.0" friction="1.2 0.01 0.001" contype="3" conaffinity="3" rgba="0.95 0.6 0.1 1"',
                                'name="carry_tote_geom" type="box" size="0.15 0.2 0.1" mass="3.0" friction="1.2 0.01 0.001" contype="3" conaffinity="3" material="mat_tote"')
    mr_scene = mr_scene.replace("  </worldbody>", "\n".join(mr_geoms) + "\n" + rack_a + "\n" + rack_b_mr + "\n" + support + "\n" + dyn_actors + "\n  </worldbody>")
    mr_scene = re.sub(r'(name="(?:b_)?tote_[^"]*"[^>]*?)rgba="[^"]*"', r'\1material="mat_cardboard"', mr_scene)
    mr_scene = re.sub(r'(name="(?:b_)?rack_board_[^"]*"[^>]*?)rgba="[^"]*"', r'\1material="mat_wood"', mr_scene)
    mr_scene = mr_scene.replace('<global azimuth="-130" elevation="-30"/>', '<global azimuth="-130" elevation="-30" offwidth="848" offheight="480"/>')
    (HERE / "scene_arms_multiroom.xml").write_text(with_shelf_totes(mr_scene))

    # 2-Story Freight-Elevator Warehouse scene (Floor 1 z=0.0 Storage -> Freight Elevator -> Floor 2 z=3.40 Dispatch)
    import layout_multistory as LMS
    R1, R2 = LMS.ROOM_F1, LMS.ROOM_F2
    Z2, HF, ST = LMS.Z_FLOOR2, LMS.H_FLOOR, LMS.SLAB_THICK
    HTOT = Z2 + HF                                                # 6.60 m total building interior height
    cx1, cy1 = (R1["x0"] + R1["x1"]) / 2, (R1["y0"] + R1["y1"]) / 2
    lx1, ly1 = R1["x1"] - R1["x0"], R1["y1"] - R1["y0"]
    cx2, cy2 = (R2["x0"] + R2["x1"]) / 2, (R2["y0"] + R2["y1"]) / 2
    lx2, ly2 = R2["x1"] - R2["x0"], R2["y1"] - R2["y0"]

    ms_geoms = [
        # Finite Floor 1 concrete slab (top flush at z = 0.000; does not extend into elevator shaft x < -11.5)
        f'    <geom name="floor_f1" type="box" pos="{cx1:g} {cy1:g} -0.05" size="{lx1 / 2:g} {ly1 / 2:g} 0.05" contype="3" conaffinity="3" material="mat_concrete"/>',
        # Floor 2 mezzanine concrete slab (y in [2.2, 11.5], top flush at z = 3.400)
        f'    <geom name="floor_f2" type="box" pos="{cx2:g} {cy2:g} {Z2 - ST / 2:g}" size="{lx2 / 2:g} {ly2 / 2:g} {ST / 2:g}" contype="3" conaffinity="3" material="mat_concrete"/>',
        # Full-height outer walls (East, South, North) + Roof ceiling
        f'    <geom name="wh_wall_e" type="box" pos="{R1["x1"] + 0.1:g} {cy1:g} {HTOT / 2:g}" size="0.1 {ly1 / 2 + 0.2:g} {HTOT / 2:g}" material="mat_wall"/>',
        f'    <geom name="wh_wall_s" type="box" pos="{cx1:g} {R1["y0"] - 0.1:g} {HTOT / 2:g}" size="{lx1 / 2 + 0.2:g} 0.1 {HTOT / 2:g}" material="mat_wall"/>',
        f'    <geom name="wh_wall_n" type="box" pos="{cx1:g} {R1["y1"] + 0.1:g} {HTOT / 2:g}" size="{lx1 / 2 + 0.2:g} 0.1 {HTOT / 2:g}" material="mat_wall"/>',
        f'    <geom name="wh_ceiling" type="box" pos="{cx1:g} {cy1:g} {HTOT + 0.05:g}" size="{lx1 / 2 + 0.2:g} {ly1 / 2 + 0.2:g} 0.05" rgba="0.82 0.84 0.86 1"/>',
        # West wall (x = -11.6) split around Floor 1 & Floor 2 Elevator Landing openings (y in [3.8, 6.2])
        f'    <geom name="wh_wall_w_s" type="box" pos="{R1["x0"] - 0.1:g} -0.35 {HTOT / 2:g}" size="0.1 4.15 {HTOT / 2:g}" material="mat_wall"/>',
        f'    <geom name="wh_wall_w_n" type="box" pos="{R1["x0"] - 0.1:g} 8.85 {HTOT / 2:g}" size="0.1 2.65 {HTOT / 2:g}" material="mat_wall"/>',
        f'    <geom name="wh_wall_w_mid" type="box" pos="{R1["x0"] - 0.1:g} 5.0 2.90" size="0.1 1.25 0.50" material="mat_wall"/>',
        f'    <geom name="wh_wall_w_top" type="box" pos="{R1["x0"] - 0.1:g} 5.0 6.20" size="0.1 1.25 0.40" material="mat_wall"/>',
        # Freight Elevator Shaft outer enclosure (x in [-14.2, -11.5], y in [3.6, 6.4], z in [0, 6.8])
        '    <geom name="wh_shaft_w" type="box" pos="-14.30 5.0 3.40" size="0.10 1.50 3.40" rgba="0.32 0.36 0.42 1"/>',
        '    <geom name="wh_shaft_s" type="box" pos="-12.85 3.50 3.40" size="1.45 0.10 3.40" rgba="0.32 0.36 0.42 1"/>',
        '    <geom name="wh_shaft_n" type="box" pos="-12.85 6.50 3.40" size="1.45 0.10 3.40" rgba="0.32 0.36 0.42 1"/>',
        '    <geom name="wh_shaft_top" type="box" pos="-12.85 5.0 6.85" size="1.45 1.50 0.05" rgba="0.32 0.36 0.42 1"/>',
        # Elevator landing door frames on Floor 1 & Floor 2
        '    <geom name="dec_ef1_jamb_s" type="box" pos="-11.50 3.78 1.20" size="0.12 0.04 1.20" material="mat_hazard" contype="0" conaffinity="0"/>',
        '    <geom name="dec_ef1_jamb_n" type="box" pos="-11.50 6.22 1.20" size="0.12 0.04 1.20" material="mat_hazard" contype="0" conaffinity="0"/>',
        '    <geom name="dec_ef1_head" type="box" pos="-11.50 5.0 2.45" size="0.12 1.26 0.06" rgba="0.92 0.72 0.12 1" contype="0" conaffinity="0"/>',
        f'    <geom name="dec_ef2_jamb_s" type="box" pos="-11.50 3.78 {Z2 + 1.20:g}" size="0.12 0.04 1.20" material="mat_hazard" contype="0" conaffinity="0"/>',
        f'    <geom name="dec_ef2_jamb_n" type="box" pos="-11.50 6.22 {Z2 + 1.20:g}" size="0.12 0.04 1.20" material="mat_hazard" contype="0" conaffinity="0"/>',
        f'    <geom name="dec_ef2_head" type="box" pos="-11.50 5.0 {Z2 + 2.45:g}" size="0.12 1.26 0.06" rgba="0.92 0.72 0.12 1" contype="0" conaffinity="0"/>',
        # Mezzanine yellow steel safety guardrail along y = 2.24 overlooking Floor 1 Storage Room
        f'    <geom name="dec_rail_top" type="box" pos="{cx2:g} 2.24 {Z2 + 1.05:g}" size="{lx2 / 2:g} 0.03 0.03" rgba="0.95 0.75 0.10 1"/>',
        f'    <geom name="dec_rail_mid" type="box" pos="{cx2:g} 2.24 {Z2 + 0.55:g}" size="{lx2 / 2:g} 0.025 0.025" rgba="0.95 0.75 0.10 1"/>',
        f'    <geom name="dec_rail_kick" type="box" pos="{cx2:g} 2.24 {Z2 + 0.08:g}" size="{lx2 / 2:g} 0.025 0.08" rgba="0.30 0.33 0.36 1"/>',
    ]
    for rx in (-11.3, -9.0, -6.5, -4.0, -1.5, 1.0):
        ms_geoms.append(f'    <geom name="dec_rail_p_{rx:g}" type="box" pos="{rx:g} 2.24 {Z2 + 0.55:g}" size="0.035 0.035 0.55" rgba="0.95 0.75 0.10 1"/>')

    def emit_floor_obstacles(obs_list, z0):
        out = []
        for name, kind, ox, oy, size, hh, rgba in obs_list:
            zc = z0 + hh
            if kind == "cyl":
                out.append(f'    <geom name="{name}" type="cylinder" pos="{ox:g} {oy:g} {zc:g}" size="{size[0]:g} {hh:g}" rgba="{rgba}"/>')
                out.append(f'    <geom name="dec_bump_{name}" type="cylinder" pos="{ox:g} {oy:g} {z0 + 0.45:g}" size="{size[0] + 0.008:.3f} 0.45" material="mat_hazard" contype="0" conaffinity="0"/>')
            else:
                hx, hy = size
                if "_part_" in name:
                    out.append(f'    <geom name="{name}" type="box" pos="{ox:g} {oy:g} {zc:g}" size="{hx:g} {hy:g} {hh:g}" material="mat_wall"/>')
                elif "pallets" in name:
                    out.append(f'    <geom name="{name}" type="box" pos="{ox:g} {oy:g} {zc:g}" size="{hx:g} {hy:g} {hh:g}" material="mat_cardboard"/>')
                    out.append(f'    <geom name="dec_wood_{name}" type="box" pos="{ox:g} {oy:g} {z0 + 0.075:g}" size="{hx + 0.01:.3f} {hy + 0.01:.3f} 0.075" material="mat_wood" contype="0" conaffinity="0"/>')
                else:
                    out.append(f'    <geom name="{name}" type="box" pos="{ox:g} {oy:g} {zc:g}" size="{hx:g} {hy:g} {hh:g}" rgba="{rgba}"/>')
                    if "machine" in name:
                        out.append(f'    <geom name="dec_base_{name}" type="box" pos="{ox:g} {oy:g} {z0 + 0.06:g}" size="{hx + 0.02:.3f} {hy + 0.02:.3f} 0.06" rgba="0.22 0.24 0.27 1" contype="0" conaffinity="0"/>')
                        out.append(f'    <geom name="dec_panel_{name}" type="box" pos="{ox:g} {oy:g} {z0 + hh * 1.15:.2f}" size="{hx + 0.005:.3f} {hy * 0.45:.3f} 0.22" rgba="0.18 0.22 0.28 1" contype="0" conaffinity="0"/>')
                        out.append(f'    <geom name="dec_pole_{name}" type="cylinder" pos="{ox + hx - 0.1:.2f} {oy + hy - 0.1:.2f} {z0 + 2 * hh + 0.18:.2f}" size="0.015 0.18" rgba="0.75 0.77 0.80 1" contype="0" conaffinity="0"/>')
                        out.append(f'    <geom name="dec_beacon_{name}" type="cylinder" pos="{ox + hx - 0.1:.2f} {oy + hy - 0.1:.2f} {z0 + 2 * hh + 0.39:.2f}" size="0.032 0.045" rgba="0.15 0.85 0.35 1" contype="0" conaffinity="0"/>')
        return out

    ms_geoms += emit_floor_obstacles(LMS.OBSTACLES_F1, 0.0)
    ms_geoms += emit_floor_obstacles(LMS.OBSTACLES_F2, Z2)

    for z0, dlist in ((0.0, LMS.DOORWAYS_F1), (Z2, LMS.DOORWAYS_F2)):
        for dname, dx, dy, dw, dh in dlist:
            lh = (HF - dh) / 2
            ms_geoms.append(f'    <geom name="wh_part_lintel_{dname}" type="box" pos="{dx:g} {dy:g} {z0 + dh + lh:g}" size="0.12 {dw / 2 + 0.02:g} {lh:g}" material="mat_wall"/>')
            for sgn, tag in ((-1, "s"), (1, "n")):
                ms_geoms.append(f'    <geom name="dec_{dname}_jamb_{tag}" type="box" pos="{dx:g} {dy + sgn * (dw / 2 - 0.025):g} {z0 + dh / 2:g}" size="0.135 0.03 {dh / 2:g}" material="mat_hazard" contype="0" conaffinity="0"/>')
            ms_geoms.append(f'    <geom name="dec_{dname}_header" type="box" pos="{dx:g} {dy:g} {z0 + dh - 0.03:g}" size="0.14 {dw / 2:g} 0.035" rgba="0.92 0.72 0.12 1" contype="0" conaffinity="0"/>')
            ms_geoms.append(f'    <geom name="dec_{dname}_thresh" type="box" pos="{dx:g} {dy:g} {z0 + 0.0015:g}" size="0.22 {dw / 2:g} 0.0015" rgba="0.30 0.33 0.36 1" contype="0" conaffinity="0"/>')

    # Floor zones, aisle markings, and lighting for both Floor 1 and Floor 2
    ms_geoms += [
        '    <geom name="dec_zone_a" type="box" pos="-0.35 0.0 0.0015" size="0.75 1.25 0.0015" rgba="0.20 0.56 0.34 0.38" contype="0" conaffinity="0"/>',
        '    <geom name="dec_elev_zone_f1" type="box" pos="-10.6 5.0 0.0015" size="0.80 1.20 0.0015" rgba="0.92 0.72 0.12 0.25" contype="0" conaffinity="0"/>',
        f'    <geom name="dec_floor_room2" type="box" pos="-1.9 8.0 {Z2 + 0.0008:g}" size="3.78 3.38 0.0008" rgba="0.26 0.42 0.58 0.20" contype="0" conaffinity="0"/>',
        f'    <geom name="dec_zone_b" type="box" pos="-0.35 8.2 {Z2 + 0.0015:g}" size="0.75 1.25 0.0015" rgba="0.20 0.46 0.68 0.38" contype="0" conaffinity="0"/>',
        f'    <geom name="dec_elev_zone_f2" type="box" pos="-10.6 5.0 {Z2 + 0.0015:g}" size="0.80 1.20 0.0015" rgba="0.92 0.72 0.12 0.25" contype="0" conaffinity="0"/>',
        f'    <geom name="dec_lane_r2_n" type="box" pos="-3.4 9.25 {Z2 + 0.0015:g}" size="2.2 0.045 0.0015" rgba="0.95 0.78 0.10 1" contype="0" conaffinity="0"/>',
        f'    <geom name="dec_lane_r2_s" type="box" pos="-3.4 7.15 {Z2 + 0.0015:g}" size="2.2 0.045 0.0015" rgba="0.95 0.78 0.10 1" contype="0" conaffinity="0"/>',
        # Distributed lighting on Floor 1 & Floor 2
        '    <light pos="-2.0 0.0 3.0" dir="0 0 -1" diffuse="0.45 0.45 0.45" specular="0.15 0.15 0.15" directional="false"/>',
        '    <light pos="-8.5 3.5 3.0" dir="0 0 -1" diffuse="0.45 0.45 0.45" specular="0.15 0.15 0.15" directional="false"/>',
        f'    <light pos="-8.5 6.5 {Z2 + 2.9:g}" dir="0 0 -1" diffuse="0.45 0.45 0.45" specular="0.15 0.15 0.15" directional="false"/>',
        f'    <light pos="-2.0 8.2 {Z2 + 2.9:g}" dir="0 0 -1" diffuse="0.50 0.50 0.50" specular="0.15 0.15 0.15" directional="false"/>',
        # Moving Freight Elevator Cab (mocap body: rides smoothly z = 0.000 -> 3.400)
        '    <body name="elev_cab" mocap="true" pos="-12.85 5.0 0.0">',
        '      <geom name="elev_floor" type="box" pos="0 0 -0.05" size="1.36 1.38 0.05" contype="3" conaffinity="3" friction="1.0 0.005 0.0001" rgba="0.34 0.37 0.40 1"/>',
        '      <geom name="elev_border" type="box" pos="0 0 0.0015" size="1.15 1.15 0.0015" contype="0" conaffinity="0" rgba="0.92 0.72 0.12 0.25"/>',
        '      <geom name="elev_cab_back" type="box" pos="-1.32 0 1.25" size="0.03 1.35 1.25" rgba="0.46 0.50 0.54 1"/>',
        '      <geom name="elev_cab_s" type="box" pos="0 -1.35 1.25" size="1.32 0.03 1.25" rgba="0.46 0.50 0.54 1"/>',
        '      <geom name="elev_cab_n" type="box" pos="0 1.35 1.25" size="1.32 0.03 1.25" rgba="0.46 0.50 0.54 1"/>',
        '      <geom name="elev_cab_top" type="box" pos="0 0 2.52" size="1.35 1.38 0.03" rgba="0.72 0.74 0.76 1"/>',
        '      <geom name="elev_cab_led" type="box" pos="0 0 2.47" size="0.50 0.50 0.015" contype="0" conaffinity="0" rgba="0.98 0.99 1.0 1"/>',
        '    </body>',
        # Sliding Landing Doors (Floor 1 & Floor 2: slide y apart from +-0.60 to +-1.85 when open)
        '    <body name="elev_door_f1_l" mocap="true" pos="-11.53 4.40 1.20"><geom name="elev_d_f1_l" type="box" size="0.03 0.60 1.20" rgba="0.54 0.58 0.62 1"/></body>',
        '    <body name="elev_door_f1_r" mocap="true" pos="-11.53 5.60 1.20"><geom name="elev_d_f1_r" type="box" size="0.03 0.60 1.20" rgba="0.54 0.58 0.62 1"/></body>',
        f'    <body name="elev_door_f2_l" mocap="true" pos="-11.53 4.40 {Z2 + 1.20:g}"><geom name="elev_d_f2_l" type="box" size="0.03 0.60 1.20" rgba="0.54 0.58 0.62 1"/></body>',
        f'    <body name="elev_door_f2_r" mocap="true" pos="-11.53 5.60 {Z2 + 1.20:g}"><geom name="elev_d_f2_r" type="box" size="0.03 0.60 1.20" rgba="0.54 0.58 0.62 1"/></body>',
    ]

    rack_b_f2 = physical_rack_xml(prefix="b_", pose=LMS.STATIONS["B"])
    rack_b_f2 = rack_b_f2.replace('pos="0 8.2 0"', f'pos="0 8.2 {Z2:g}"')
    rack_b_f2 = rack_b_f2.replace("    </body>", "\n".join(tag_geoms_b) + "\n    </body>")
    ms_scene = tscene.replace("g1 arms tote scene", "g1 arms multistory scene")
    ms_scene = ms_scene.replace('<statistic center="0 0 0.8" extent="3"/>', f'<statistic center="{cx1:g} {cy1:g} 2.5" extent="16"/>')
    ms_scene = ms_scene.replace("  </asset>", "\n".join(tag_assets + wh_assets) + "\n  </asset>")
    # Remove infinite groundplane in multistory (replaced by finite floor_f1 + moving elev_floor + floor_f2)
    ms_scene = re.sub(r'\s*<geom name="floor"[^>]*/>\n?', "\n", ms_scene)
    ms_scene = ms_scene.replace('name="carry_tote_geom" type="box" size="0.15 0.2 0.1" mass="3.0" friction="1.2 0.01 0.001" contype="3" conaffinity="3" rgba="0.95 0.6 0.1 1"',
                                'name="carry_tote_geom" type="box" size="0.15 0.2 0.1" mass="3.0" friction="1.2 0.01 0.001" contype="3" conaffinity="3" material="mat_tote"')
    ms_scene = ms_scene.replace("  </worldbody>", "\n".join(ms_geoms) + "\n" + rack_a + "\n" + rack_b_f2 + "\n" + support + "\n" + dyn_actors + "\n  </worldbody>")
    ms_scene = re.sub(r'(name="(?:b_)?tote_[^"]*"[^>]*?)rgba="[^"]*"', r'\1material="mat_cardboard"', ms_scene)
    ms_scene = re.sub(r'(name="(?:b_)?rack_board_[^"]*"[^>]*?)rgba="[^"]*"', r'\1material="mat_wood"', ms_scene)
    ms_scene = ms_scene.replace('<global azimuth="-130" elevation="-30"/>', '<global azimuth="-130" elevation="-30" offwidth="848" offheight="480"/>')
    (HERE / "scene_arms_multistory.xml").write_text(with_shelf_totes(ms_scene))
    print("wrote g1_23dof_slam.xml, scene_arms_dock.xml, scene_arms_tote.xml, scene_arms_rack.xml, scene_arms_mission.xml, scene_arms_multiroom.xml, scene_arms_multistory.xml")


if __name__ == "__main__":
    main()
