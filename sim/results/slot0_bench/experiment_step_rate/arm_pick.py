"""Both arms at the rack: closed-loop servoing of the hands to a tote (servo_pads) and of the held tote to a place (servo_held), on the 23-DoF robot.

The hands hold the tote by squeezing it (arm_reach.CarryEnv), there is no weld.  The whole pick / carry / place sequence is arms_mission.run_mission."""
import math

import numpy as np
import mujoco

import layout as L
from arm_reach import ARM, GRIP_DZ, CarryEnv, Hand, set_tote_pose, solve_pose
from dock_env import POLICY_DT

REACH_X = 0.42                                  # tote centre in front of the pelvis while the hands are in the rack: the most the arms reach comfortably


def pick_x(recess):
    """Pelvis x (dock-goal frame) at which the hands take a tote sitting `recess` m behind the beam front."""
    return L.XF + recess + L.TOTE_HALF[0] - REACH_X
CARRY_PARAMS = dict(i_max=0.45, vlim0=0.40)     # see arms_check.py: the tote pulls the policy forward harder than the default servo bounds allow
ROT_W = 0.15                                    # m/rad, weight of the hands' tilt against their position in the arm servo
RIGID_W = 0.3                                   # m/rad, weight of "the hands do not turn against the tote" when both arms move it (servo_held)
HELD_W = (0.10, 0.05, 0.10)                     # m/rad, weight of the held tote's roll, pitch, yaw against its position (roll 0.03 let it swing +-9 deg with the body's sway)
WINDUP = 0.08                                   # rad
RACK_SLAB = None                                           # the rack does not collide with the robot (see gen_arms_model.py)
FF_CARRY = (-1.464, -0.05, -0.498)             # integral preload of pi_avg while carrying the tote (arms_check.py --part carry)
CARRY_REL = (0.28, 0.0, 0.25)                   # where the tote ends up in the pelvis frame


def smooth(a):
    return a * a * (3 - 2 * a)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class TurnCtrl:
    """Turn to `target_yaw` (default pi) on the spot.  bias = the command that held the position just before (cancels the drift); P and a world-frame I term on the
    start position keep the circle within ~6 cm (leave_probe2.py: wz 0.3 rad/s, kp 1.5, ki 0.5)."""

    def __init__(self, x0, y0, bias, wz_max=0.3, kp=1.5, ki=0.5, target_yaw=math.pi):
        self.x0, self.y0, self.bias, self.wz_max, self.kp, self.ki, self.target_yaw = x0, y0, bias, wz_max, kp, ki, target_yaw
        self.acc = np.zeros(2)
        self.cmd = np.zeros(3)
        self.i = np.zeros(3)

    def step(self, pose):
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        ex, ey = self.x0 - x, self.y0 - y
        self.acc = np.clip(self.acc + self.ki * np.array([ex, ey]) * 0.02, -0.4, 0.4)
        ib = np.array([c * self.acc[0] + s * self.acc[1], -s * self.acc[0] + c * self.acc[1]])
        bx, by = c * ex + s * ey, -s * ex + c * ey
        wz = float(np.clip(1.5 * wrap(self.target_yaw - yaw), -self.wz_max, self.wz_max))
        return (float(np.clip(self.bias[0] + self.kp * bx + ib[0], -0.7, 0.7)), float(np.clip(self.bias[1] + self.kp * by + ib[1], -0.4, 0.4)), wz)


class WalkCtrl:
    """Walk away facing -x: command 0 already walks forward at the drift speed; keep the heading and the lateral position."""

    def __init__(self, y0):
        self.y0 = y0
        self.cmd = np.zeros(3)
        self.i = np.zeros(3)

    def step(self, pose):
        x, y, yaw = pose
        ey = self.y0 - y                                     # facing -x: body y is world -y
        return (0.0, float(np.clip(-0.8 * ey, -0.2, 0.2)), float(np.clip(1.5 * wrap(math.pi - yaw), -0.4, 0.4)))


class PickEnv(CarryEnv):
    def __init__(self, **kw):
        super().__init__(scene="scene_arms_rack.xml", **kw)
        m = self.m
        self.rack = {g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("rack_") and m.geom_contype[g]}
        self.support = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pick_support")
        self.support_mocap = int(m.body_mocapid[m.geom_bodyid[self.support]])
        self.rack.add(self.support)
        self.tote_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "carry_tote_geom")

    def reset_pick(self, y, level, slot, recess, dy=0.0, kg=3.0, z_top=None):
        m, d = self.m, self.d
        self.reset(0.0, y, 0.0, tote_kg=0.0)                          # arms at zero at the dock goal, tote parked
        m.body_mass[self.tote_body] = kg
        zt = (L.BEAM_Z[level] + 0.045) if z_top is None else z_top
        pos = np.array([L.XF + recess + L.TOTE_HALF[0], L.SLOT_Y[slot] + dy, zt + L.TOTE_HALF[2] + 0.002])
        set_tote_pose(self, self.tote_qadr, pos, np.array([1.0, 0, 0, 0]))
        d.mocap_pos[self.support_mocap] = (pos[0], pos[1], zt - 0.005)
        m.body_gravcomp[self.tote_body] = 0.0
        mujoco.mj_forward(m, d)
        return self

    # ---- helpers -------------------------------------------------------------------------------------
    def pelvis_pose(self):
        return self.d.xpos[self.pelvis].copy(), self.d.xquat[self.pelvis].copy()

    def rack_contacts(self):
        """Names of robot bodies touching the rack right now."""
        out = set()
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if a in self.rack and self.m.geom_bodyid[b] != 0 and b != self.tote_geom and self.m.geom_bodyid[b] != self.tote_body:
                    out.add(mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, self.m.geom_bodyid[b]))
        return out

    def pad_gaps(self):
        """Signed gap [m] between each pad's contact surface and the tote's side face (0 = touching, > 0 = open), in the tote frame."""
        d, out = self.d, []                                    # TRUE tote pose: log only
        tq = d.xmat[self.tote_body].reshape(3, 3)
        for side, sgn in (("left", 1.0), ("right", -1.0)):
            h = Hand(self.m, side)
            c = (h.plate(d)[0] - d.xpos[self.tote_body]) @ tq
            out.append(sgn * c[1] - h.thick / 2 - L.TOTE_HALF[1])
        return out

    def servo_pads(self, dx, depth, dz, gain=0.8, step_max=0.02, lam=1e-3, ref=None):
        """One closed-loop step: move the arm joint TARGETS so that each hand goes to the side face of a tote at pose `ref` = (position, 3x3
        rotation) (default: the tote's TRUE pose, for the stand-alone tests only), depth < 0 = open, dx / dz along the tote's x / z from the grip point,
        which is GRIP_DZ above the tote's centre.  Damped least squares on the hand Jacobian; the pelvis sways, the tote does not, so the open-loop IK of a
        phase start is not accurate enough for the last centimetres.  While the hands grip, only their middle is steered: their distance belongs to the
        squeeze (CarryEnv._press).  Returns the largest hand error [m]."""
        m, d = self.m, self.d
        pos, tq = (d.xpos[self.tote_body], d.xmat[self.tote_body].reshape(3, 3)) if ref is None else ref
        worst = 0.0
        idx = {n: i for i, n in enumerate(self.hold_names)}
        errs = []
        for h, sgn in zip(self.hands, (1.0, -1.0)):
            errs.append(pos + tq @ np.array([dx, sgn * (L.TOTE_HALF[1] + h.thick / 2 - depth), GRIP_DZ + dz]) - d.geom_xpos[h.geom])
        if self.grip_ref > 0.0:
            y = tq[:, 1]
            both = 0.5 * (errs[0] @ y + errs[1] @ y)
            errs = [e + (both - e @ y) * y for e in errs]
        for h, err, sgn in zip(self.hands, errs, (1.0, -1.0)):
            side, (cur, n, _) = h.side, h.plate(d)
            worst = max(worst, float(np.linalg.norm(err)))
            # 5 joints, 5 constraints: where the fingertips are, and that the hand stays flat to the tote's side (its pitch along the side is what is left over)
            tilt = np.cross(n, -sgn * tq[:, 1])
            jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, jacp, jacr, cur, h.body)
            cols = [int(m.jnt_dofadr[j]) for j in h.joints]
            axes = ROT_W * tq[:, [0, 2]].T
            J = np.vstack([jacp[:, cols], axes @ jacr[:, cols]])
            e = np.r_[err, axes @ tilt]
            # the pelvis sways +-4 cm with the gait: take the hand's motion that is not the arm's own (IMU / leg odometry) out ahead of the error it would cause
            base = np.array(d.qvel)
            base[cols] = 0.0
            v = np.r_[jacp @ base, axes @ (jacr @ base)]
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(len(e)), gain * e - v * POLICY_DT)
            dq = np.clip(dq, -step_max, step_max)
            for j, name in enumerate(ARM):
                k, q = idx[f"{side}_{name}_joint"], d.qpos[m.jnt_qposadr[h.joints[j]]]
                # the target may run ahead of the joint by WINDUP at most: against something that does not give (the tote on the board) the arm pushes with a
                # bounded force instead of winding up and shoving the robot away
                self.hold_target[k] = np.clip(np.clip(self.hold_target[k] + dq[j], q - WINDUP, q + WINDUP), h.lo[j], h.hi[j])
        return worst

    def servo_held(self, p, R, gain=0.12, step_max=0.03, lam=1e-3, yield_v=None, still=(1.0,) * 6, lead=0.0):
        """One closed-loop step of BOTH arms together: move the held tote (held_tote: encoders) towards centre `p`, rotation `R`, without turning the hands
        against it.  Ten joints; the two hands on a rigid tote leave four free motions: x, y, z are followed, the tote's rotation as far as it comes.  Steered
        one by one (servo_pads) the hands pitch up to 20 deg against each other while the pelvis sways, and walk the tote round between the fingertips.
        `yield_v`: along axis 0 of `R` (into the shelf) the hands do not go for `p`: they stand still in the world and move at this speed [m/s].  With three numbers
        the same along axis 1 (sideways) and in turning about the vertical [rad/s].
        `still`: how much of the body's own motion the hands take out, along world x y z and about roll pitch yaw: 1 = the tote stands still in the world, 0 = it rides with
        the body and `gain` (one number, or six in the same order) only brings it back to its place.  gain: 0.12 holds it within 3 mm in height; at 0.5 the loop swings +-3 cm and the tote slips 2 cm in 4 s, or out of the hands (arms raised).
        `lead`: share of the joint speeds this step asks for that the motors are told as well (hold_dq).  With 0 the joints' damping makes the hands trail the sway by 30 deg of a
        gait cycle; with 1 by about 10."""
        m, d = self.m, self.d
        Rh, mid = self.hands_frame()
        pt, Rt = self.held_tote()
        x, y, z = Rh.T
        cols = np.concatenate([dof for dof in self.hand_dof])
        J = []
        for h in self.hands:
            c, n, l = h.plate(d)
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, jp, jr, c, h.body)
            J.append((c, n, l, jp, jr))
        (cl, nl, ll, vl, wl), (cr, nr, lr, vr, wr) = J
        w = float(np.linalg.norm(cl - cr))
        roll, yaw, pitch = z @ (vl - vr) / w, -x @ (vl - vr) / w, 0.5 * y @ (wl + wr)         # the tote's turning rate, from where the hands go
        omega = np.outer(x, roll) + np.outer(y, pitch) + np.outer(z, yaw)
        tl, tr = np.cross(nl, -y), np.cross(nr, y)                                             # what each hand is out of flat
        twist = math.atan2(np.cross(lr, ll) @ y, ll @ lr) - self.in_twist
        rigid = np.vstack([y @ (vl - vr), RIGID_W * (x @ wl - roll), RIGID_W * (x @ wr - roll), RIGID_W * (z @ wl - yaw), RIGID_W * (z @ wr - yaw), RIGID_W * (y @ (wl - wr))])
        e_rigid = RIGID_W * np.array([0.0, x @ tl, x @ tr, z @ tl, z @ tr, -twist])
        a = pt - mid
        move = 0.5 * (vl + vr) + np.stack([omega[1] * a[2] - omega[2] * a[1], omega[2] * a[0] - omega[0] * a[2], omega[0] * a[1] - omega[1] * a[0]])
        W = np.asarray(HELD_W)[:, None] * np.asarray(R).T                                      # rotation error about the axes of the wanted pose
        turn = 0.5 * sum(np.cross(Rt[:, i], np.asarray(R)[:, i]) for i in range(3))
        aim = np.vstack([move, W @ omega])
        base = np.array(d.qvel)
        base[cols] = 0.0
        A = np.vstack([rigid, aim])[:, cols]
        g6 = np.broadcast_to(np.asarray(gain, float), 6)
        go = g6[:3] * (np.asarray(p) - pt)
        if yield_v is not None:
            for i, v in enumerate(np.atleast_1d(yield_v)[:2]):
                ax = np.asarray(R)[:, i] * [1.0, 1.0, 0.0]
                ax = ax / np.linalg.norm(ax)
                go = go + ax * (v * POLICY_DT - ax @ go)
        spin = g6[3:] * (W @ turn)
        if yield_v is not None and np.size(yield_v) == 3:
            spin[2] = HELD_W[2] * yield_v[2] * POLICY_DT
        e = np.r_[g6.max() * e_rigid, np.r_[go, spin] - np.asarray(still) * (aim @ base) * POLICY_DT]
        dq = np.clip(np.linalg.solve(A.T @ A + lam * np.eye(len(cols)), A.T @ e), -step_max, step_max)
        k = np.concatenate([idx for idx in self.hand_idx])
        q = d.qpos[self.hold_qadr[k]]
        lo, hi = np.concatenate([h.lo for h in self.hands]), np.concatenate([h.hi for h in self.hands])
        self.hold_target[k] = np.clip(np.clip(self.hold_target[k] + dq, q - WINDUP, q + WINDUP), lo, hi)
        self.hold_dq[k] = lead * dq / POLICY_DT
        return float(np.linalg.norm(np.asarray(p) - pt))

    def target_for(self, tote_rel, depth, pel=None, reg=0.0):
        pose = solve_pose(self.m, depth, tote_rel, pel=pel or self.pelvis_pose(), rack=RACK_SLAB, reg=reg,
                          q0={n: float(v) for n, v in zip(self.hold_names, self.hold_target)})
        t = self.hold_target.copy()
        idx = {n: i for i, n in enumerate(self.hold_names)}
        for n, v in pose.items():
            t[idx[n]] = v
        return t
