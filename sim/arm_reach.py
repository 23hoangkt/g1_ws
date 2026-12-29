#!/usr/bin/env python3
"""Arm poses for holding a tote between the two hands (MuJoCo adapter: inverse kinematics of the 5-joint arms), and the hold test.

Each hand touches the tote with its four fingertips; `{side}_hand_pad` is the plane through them (gen_arms_model.add_fingertips).  Held pose = both planes flat
against the tote's two long sides (|y| = half width), the fingertips at the middle of the tote.  `depth < 0` is an open pose: the hands just outside the tote.
The grip itself is a commanded force, not a position (grasp).
"""
import math

import numpy as np
import mujoco
from scipy.optimize import least_squares

ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll"]
TOTE_REL = (0.28, 0.0, 0.22)                       # carry position in the pelvis frame: as far back as the elbows allow (Step 6a), a little lower than Steps 3-5
TOTE_HALF = (0.15, 0.20, 0.10)


class Hand:
    """One rubber hand: the collision paddle, its plate centre and its thin / long axes in the geom frame."""

    def __init__(self, m, side):
        self.m, self.side = m, side
        self.body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_wrist_roll_rubber_hand")
        self.geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_hand_pad")      # the flat grip pad added by gen_arms_model.py
        self.c_loc = np.zeros(3)
        self.n_loc, self.l_loc = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])      # pad frame: z = normal toward the tote, x = long axis
        self.thick = 2 * float(m.geom_size[self.geom][2])
        self.joints = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{j}_joint") for j in ARM]
        self.qadr = [int(m.jnt_qposadr[j]) for j in self.joints]
        self.lo = np.array([m.jnt_range[j][0] for j in self.joints])
        self.hi = np.array([m.jnt_range[j][1] for j in self.joints])

    def plate(self, d):
        R = d.geom_xmat[self.geom].reshape(3, 3)
        return d.geom_xpos[self.geom] + R @ self.c_loc, R @ self.n_loc, R @ self.l_loc


def solve_side(m, side, tote_rel=TOTE_REL, half=TOTE_HALF, depth=0.03, q0=None, clearance=0.01, pen_w=3.0, n_starts=12, pel=None, rack=None, reg=0.0):
    """Joint angles (5) that put the side's fingertips flat against the tote's side face.  `tote_rel` is the point between the two hands (pelvis frame): the
    tote's centre is GRIP_DZ below it."""
    h = Hand(m, side)
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    # pelvis pose the targets are expressed in: upright at its zero-pose height, or the actual (position, wxyz quaternion) of a running robot
    pel_pos, pel_q = (np.array([0.0, 0.0, 0.793]), np.array([1.0, 0.0, 0.0, 0.0])) if pel is None else (np.asarray(pel[0], float), np.asarray(pel[1], float))
    Rp = np.zeros(9)
    mujoco.mju_quat2Mat(Rp, pel_q)
    Rp = Rp.reshape(3, 3)
    d.qpos[0:3], d.qpos[3:7] = pel_pos, pel_q
    sgn = 1.0 if side == "left" else -1.0
    # the plate's centre sits half a plate thickness outside the face (minus the squeeze); the plate's normal is the world y axis
    target = np.array(tote_rel) + np.array([0.0, sgn * (half[1] + h.thick / 2 - depth), 0.0])           # in the pelvis frame

    # the rest of the arm (shoulder / elbow links) must stay out of the tote: its collision hulls, as vertex clouds, may not enter the box
    arm_geoms = []
    for bn in ("shoulder_roll_link", "shoulder_yaw_link", "elbow_link"):
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_{bn}")
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == b and m.geom_contype[g] and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
                arm_geoms.append((g, v[::max(1, len(v) // 300)]))
    box_c, box_h = np.array(tote_rel) - np.array([0.0, 0.0, GRIP_DZ]), np.array(half) + clearance
    # optional rack slab, in the WORLD frame: everything with x > rack[0] and z < rack[1] is shelf (beam + board).  Vertices of the arm links, the
    # mitten and the pad must stay clear of it by 2.5 cm (the arms have to pass above the board).
    slab_pts = []
    if rack is not None:
        hand_body = h.body
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and (b == hand_body or g in [x[0] for x in arm_geoms]):
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
                slab_pts.append((g, v[::max(1, len(v) // 200)]))
        sz = m.geom_size[h.geom]
        corners = np.array([[sx * sz[0], sy * sz[1], sz_ * sz[2]] for sx in (-1, 1) for sy in (-1, 1) for sz_ in (-1, 1)])
        slab_pts.append((h.geom, corners))

    def res(q):
        d.qpos[h.qadr] = q
        mujoco.mj_kinematics(m, d)
        c, n, l = h.plate(d)
        c, n, l = Rp.T @ (c - pel_pos), Rp.T @ n, Rp.T @ l
        pen = []
        for g, v in arm_geoms:
            p = (d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T - pel_pos) @ Rp
            inside = np.abs(p - box_c) - box_h                        # < 0 on all axes = inside the inflated box
            pen.append(np.where((inside < 0).all(axis=1), -inside.max(axis=1), 0.0))
        sl = []
        for g, v in slab_pts:
            pw = d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T
            depth_ = np.minimum(pw[:, 0] - (rack[0] - 0.025), (rack[1] + 0.025) - pw[:, 2])
            sl.append(np.where(depth_ > 0, depth_, 0.0))
        extra = [pen_w * np.concatenate(sl)] if sl else []
        reg_res = [reg * (q - q0)] if (reg and q0 is not None) else []
        return np.concatenate([c - target, 0.15 * np.cross(n, [0, 1, 0]), 0.005 * np.cross(l, [1, 0, 0]), pen_w * np.concatenate(pen)] + extra + reg_res)

    rng = np.random.default_rng(0)
    starts = [np.zeros(5) if q0 is None else q0] + [np.clip(rng.uniform(-0.6, 0.6, 5), h.lo + 1e-2, h.hi - 1e-2) for _ in range(n_starts - 1)]
    starts = [np.clip(q, h.lo + 2e-3, h.hi - 2e-3) for q in starts]
    sols = [least_squares(res, q, bounds=(h.lo + 1e-3, h.hi - 1e-3)) for q in starts]
    sol = min(sols, key=lambda r: r.cost)
    r = res(sol.x)
    n_pen = sum(len(v) for _, v in arm_geoms)
    return sol.x, float(np.linalg.norm(r[:3])), float(np.linalg.norm(r[3:6]) / 0.15), float(r[9:9 + n_pen].max() / pen_w)


def solve_pose(m, depth, tote_rel=TOTE_REL, half=TOTE_HALF, verbose=False, pen_w=1.0, pel=None, q0=None, rack=None, reg=0.0):
    """{joint name: angle} for both arms at the given squeeze depth."""
    out = {}
    solve_pose.last = {}
    for side in ("left", "right"):
        q, e_pos, e_ang, e_pen = solve_side(m, side, tote_rel, half, depth, clearance=0.0, pen_w=pen_w, pel=pel, rack=rack, reg=reg,
                                            q0=None if q0 is None else np.array([q0[f'{side}_{j}_joint'] for j in ARM]), n_starts=12 if q0 is None else 1)
        out.update({f"{side}_{j}_joint": float(v) for j, v in zip(ARM, q)})
        solve_pose.last[side] = (e_pos, e_ang, e_pen)
        if verbose:
            print(f"  {side}: q = {np.round(q, 3)}  position error {1000 * e_pos:.1f} mm  plate tilt {math.degrees(math.asin(min(1, e_ang))):.1f} deg  "
                  f"arm links inside the tote box by up to {1000 * e_pen:.1f} mm")
    return out


def self_contacts(m, d):
    """Contacts between robot bodies (not the tote, not the floor) at the current state."""
    bad = []
    for c in d.contact[:d.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        n1, n2 = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in (b1, b2))
        if "tote" in (n1 or "") + (n2 or "") or b1 == 0 or b2 == 0:
            continue
        bad.append((n1, n2))
    return bad


def tote_world(env, rel=TOTE_REL):
    d = env.d
    return d.xpos[env.pelvis] + d.xmat[env.pelvis].reshape(3, 3) @ np.asarray(rel), d.xquat[env.pelvis].copy()


def set_tote_pose(env, qadr, pos, quat):
    env.d.qpos[qadr:qadr + 3] = pos
    env.d.qpos[qadr + 3:qadr + 7] = quat
    env.d.qvel[env.m.jnt_dofadr[env.m.body_jntadr[env.tote_body]]:][:6] = 0.0


GRIP_N = 60.0                                     # N, how hard each hand presses on the tote (3 kg: 14.7 N per hand at rest, up to ~30 N with the gait's sway)
GRIP_RATE = 180.0                                 # N/s
GRIP_DZ = 0.04                                    # m, the hands hold the tote this far above its centre: it then hangs level by itself like a pendulum.  Gripped at the centre it
                                                  # turned nose down between the hands at 0.2-0.6 deg per second of walking
GRIP_FLOAT = 0.15                                 # per policy tick: how fast the arm PD lets go of the squeeze direction (see CarryEnv._press)


def grasp(env, force=GRIP_N):
    """Press the fingertips on the tote's sides: `force` per hand along the hand's inward normal, as a joint-torque feed-forward J^T f (CarryEnv.step) on top of
    the arm PD.  Nothing else holds the tote: it stays up by friction or it falls.  Uses only the arm encoders and the arm model."""
    env.grip_ref = force


def release(env):
    env.grip_ref = 0.0


# ------------------------------------------------------------------------------------------------ carrying robot ----
from dock_env import G1Env as _G1Env, POLICY_DT


class CarryEnv(_G1Env):
    """The 23-DoF robot with a physical tote held between its hands by friction (see grasp).  Same interface as G1Env: reset(x, y, yaw, tote_kg)
    puts the robot at the pose with the tote already in its hands when tote_kg > 0 (test starts only: the mission takes it from the shelf), and with the
    tote parked far away (arms at the zero pose) when 0.  The payload is NOT added to the pelvis: its weight reaches the robot through the arms."""

    def __init__(self, tote_rel=TOTE_REL, depth=0.0, kp_scale=2.0, scene="scene_arms_tote.xml"):
        super().__init__(scene)
        m = self.m
        self.tote_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "carry_tote")
        self.tote_qadr = int(m.jnt_qposadr[m.body_jntadr[self.tote_body]])
        self.tote_rel = tote_rel
        self.hold_kp = self.hold_kp * kp_scale
        self.hold_vel = np.zeros(len(self.hold_names))       # wanted joint speeds for the next policy tick (arm_pick.servo_pads)
        pose = solve_pose(m, depth, tote_rel)
        idx = {n: i for i, n in enumerate(self.hold_names)}
        self.held_target = np.zeros(len(idx))
        for n, v in pose.items():
            self.held_target[idx[n]] = v
        self.hands = [Hand(m, s) for s in ("left", "right")]
        self.hand_idx = [[idx[f"{h.side}_{j}_joint"] for j in ARM] for h in self.hands]
        self.hand_dof = [[int(m.jnt_dofadr[j]) for j in h.joints] for h in self.hands]
        self.tip_pairs = [i for i in range(m.npair) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_PAIR, i) or "").startswith("grip_")]
        self.tip_side = {g: k for k, s in enumerate(("left", "right")) for i in range(4) for g in [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{s}_tip_{i}")]}
        self.hold_act = np.arange(self.num_actions, m.nu)
        self.grip = self.grip_ref = self.lift_n = 0.0
        self.hover = 0.0                                # share of the tote's weight taken off (only while a test start lets it down into the hands)

    def set_mu(self, mu):
        """Friction coefficient between the fingertips and the tote."""
        self.m.pair_friction[self.tip_pairs, 0:2] = mu

    def _press(self):
        """Hybrid force / position control of the two arms while they grip: along the squeeze (the two hands moving towards each other) the arms give a FORCE,
        `grip` newtons, and their position targets follow the hands so that the PD adds nothing; everything else (where the tote is held, its weight) stays
        position-controlled.  `lift_n` newtons upwards (both hands together) are added as they are: the tote's weight, so that it leaves a shelf without the arms having to sag
        first.  Encoders, arm model and commanded torques only."""
        self.grip += float(np.clip(self.grip_ref - self.grip, -GRIP_RATE * POLICY_DT, GRIP_RATE * POLICY_DT))
        self.hold_tau[:] = self.hold_kd * self.hold_vel              # what a real G1 motor command does with its `dq` field
        self.hold_vel[:] = 0.0
        if self.grip <= 0.0:
            return
        Jn, en = [], []
        for h, idx, dof in zip(self.hands, self.hand_idx, self.hand_dof):
            jac = np.zeros((3, self.m.nv))
            c, n, _ = h.plate(self.d)
            mujoco.mj_jac(self.m, self.d, jac, None, c, h.body)
            j = n @ jac[:, dof]                                        # joint speeds -> speed of the hand along its inward normal
            Jn.append(j)
            en.append(float(j @ (self.d.qpos[self.hold_qadr[idx]] - self.hold_target[idx])))        # how far the hand is ahead of its target, inward
            self.hold_tau[idx] += j * self.grip + 0.5 * self.lift_n * jac[2, dof]
        e = 0.5 * (en[0] + en[1])                                      # common to both hands = a change of their distance, not of the tote's place
        for j, idx in zip(Jn, self.hand_idx):
            self.hold_target[idx] += GRIP_FLOAT * e * j / float(j @ j)

    def held_in_pelvis(self):
        """Middle of the two hands' contact planes in the pelvis frame, from the arm encoders: where the tote's centre is while it is held."""
        d = self.d
        mid = 0.5 * (self.hands[0].plate(d)[0] + self.hands[1].plate(d)[0])
        return d.xmat[self.pelvis].reshape(3, 3).T @ (mid - d.xpos[self.pelvis])

    def hands_frame(self):
        """(rotation, origin) of the pair of hands in the simulator frame, from the arm encoders: y from the right to the left hand, x along the fingers."""
        (cl, _, ll), (cr, _, lr) = (h.plate(self.d) for h in self.hands)
        y = (cl - cr) / np.linalg.norm(cl - cr)
        x = ll + lr
        x = x - (x @ y) * y
        x /= np.linalg.norm(x)
        return np.stack([x, y, np.cross(x, y)], axis=1), 0.5 * (cl + cr)

    def note_grasp(self, pos, R):
        """Remember where the tote (as PERCEIVED: centre, rotation) sits between the hands at the moment they close on it."""
        Rh, ph = self.hands_frame()
        c = Rh.T @ (np.asarray(pos) - ph)
        ll, lr = (h.plate(self.d)[2] for h in self.hands)
        self.in_twist = math.atan2(np.cross(lr, ll) @ Rh[:, 1], ll @ lr)                # how much the left hand is pitched against the right one
        self.in_hands = (np.array([c[0], 0.0, c[2]]), Rh.T @ np.asarray(R))          # sideways it is in the middle: the hands press from both sides

    def seat(self):
        """How the tote sits between the hands right now, from the encoders: (its rotation against the pair of hands, how much the left hand is pitched against the right one).
        Hanging free it lies flat against the fingertips of both hands, so its roll and yaw are those of their two faces.  How far it is turned about the axis between the hands
        cannot be told that way and stays as believed."""
        (_, nl, ll), (_, nr, lr) = (h.plate(self.d) for h in self.hands)
        Rh = self.hands_frame()[0]
        y = (nr - nl) / np.linalg.norm(nr - nl)
        x = self.held_tote()[1][:, 0]
        x = x - (x @ y) * y
        x /= np.linalg.norm(x)
        return Rh.T @ np.stack([x, y, np.cross(x, y)], axis=1), math.atan2(np.cross(lr, ll) @ Rh[:, 1], ll @ lr)

    def note_seat(self, seats):
        """Believe the mean of these `seat()`s from now on.  What `note_grasp` noted is how the hands met the tote on the shelf: up to 8 deg pitched against each other.  In the
        lift they settle flat on it, and arms that later hold the pair in the pose noted first (arm_pick.servo_held) twist it again, which turns the tote by about 0.6 of that."""
        u, _, vt = np.linalg.svd(np.mean([R for R, _ in seats], axis=0))
        self.in_hands, self.in_twist = (self.in_hands[0], u @ vt), float(np.mean([t for _, t in seats]))

    def held_tote(self):
        """(centre, rotation) of the tote, from the encoders and note_grasp: it is taken to move with the hands.  What it slips afterwards is not seen."""
        Rh, ph = self.hands_frame()
        c, R = self.in_hands
        return ph + Rh @ c, Rh @ R

    def hand_gap(self):
        """Distance between the two contact planes [m], from the encoders: the tote's width while there is a tote between them."""
        a, b = self.hands
        return float(np.linalg.norm(a.plate(self.d)[0] - b.plate(self.d)[0])) - a.thick

    def tote_in_pelvis(self):
        """TRUE tote position in the pelvis frame (log and judge)."""
        d = self.d
        return d.xmat[self.pelvis].reshape(3, 3).T @ (d.qpos[self.tote_qadr:self.tote_qadr + 3] - d.xpos[self.pelvis])

    def step(self, cmd, on_substep=None):
        self._press()
        if self.hover > 0.0:
            self.hover = max(0.0, self.hover - POLICY_DT)
            self.m.body_gravcomp[self.tote_body] = self.hover
        super().step(cmd, on_substep)

    def tip_forces(self):
        """True contact force of each hand on the tote [N], for the log and the judge only: [(normal, tangential), ...] left, right."""
        out = np.zeros((2, 2))
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            k = self.tip_side.get(int(c.geom1), self.tip_side.get(int(c.geom2)))
            if k is not None:
                f = np.zeros(6)
                mujoco.mj_contactForce(self.m, self.d, i, f)
                out[k] += (f[0], math.hypot(f[1], f[2]))
        return out

    def reset(self, x=0.0, y=0.0, yaw=0.0, tote_kg=0.0, tote_pos=None):
        m, d = self.m, self.d
        m.body_gravcomp[self.tote_body] = 1.0           # never 0 around mj_setConst (ngravcomp would become 0 for the rest of the run)
        self.grip = self.grip_ref = self.hover = self.lift_n = 0.0
        self.hold_tau[:] = 0.0
        super().reset(x, y, yaw, tote_kg=0.0)
        if tote_kg > 0:
            m.body_mass[self.tote_body] = tote_kg
            self.hold_target = self.held_target.copy()
            d.qpos[self.hold_qadr] = self.hold_target
            mujoco.mj_forward(m, d)
            mid = 0.5 * (self.hands[0].plate(d)[0] + self.hands[1].plate(d)[0])
            set_tote_pose(self, self.tote_qadr, mid - np.array([0.0, 0.0, GRIP_DZ]), np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]))
            mujoco.mj_forward(m, d)
            self.note_grasp(d.xpos[self.tote_body], d.xmat[self.tote_body].reshape(3, 3))
            grasp(self)
            self.grip = self.grip_ref
            self.hover = 1.0                            # its weight comes on over the first second
        else:
            self.hold_target = np.zeros(len(self.hold_names))
            d.qpos[self.tote_qadr:self.tote_qadr + 3] = (100.0, 100.0, 1.0)
            mujoco.mj_forward(m, d)
        return self
