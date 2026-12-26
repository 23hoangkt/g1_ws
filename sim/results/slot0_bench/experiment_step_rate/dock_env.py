#!/usr/bin/env python3
"""MuJoCo + pre-trained G1 policy adapter for controller / docking experiments.

Adapter only: it turns a base velocity command [vx, vy, wz] (body frame) into 50 Hz policy
steps and exposes the true pelvis state.  No strategy logic lives here (see dock_domain.py),
and nothing here imports ROS, so thousands of trials can run in plain processes.

The policy is an LSTM with its state buffered inside the TorchScript module and no reset
method, so reset() re-loads the module for a clean state.
"""
import math
import warnings
from pathlib import Path

import numpy as np
import mujoco
import torch
import yaml

warnings.filterwarnings("ignore", category=FutureWarning)
torch.set_num_threads(1)

RL_ROOT = Path("/home/kt/humanoid/unitree_rl_gym")
HERE = Path(__file__).resolve().parent

DT = 0.0025                  # physics step (400 Hz), same as record_bag.py
DECIMATION = 8               # -> 50 Hz policy
POLICY_DT = DT * DECIMATION  # 0.02 s
GAIT_PERIOD = 0.8            # s, phase clock the policy was trained with
FALL_HEIGHT = 0.45           # pelvis z below this = fallen

# the tote: a 30 x 40 x 20 cm box held in front of the chest (pelvis frame)
TOTE_POS = (0.25, 0.0, 0.25)
TOTE_HALF = (0.15, 0.20, 0.10)


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def quat_from_yaw(yaw):
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def gravity_orientation(q):
    qw, qx, qy, qz = q
    return np.array([2 * (-qz * qx + qw * qy),
                     -2 * (qz * qy + qw * qx),
                     1 - 2 * (qw * qw + qz * qz)])


def add_payload(m, body_id, mass, pos, half):
    """Add a box payload to a body that has an explicit <inertial>.

    MuJoCo ignores geom masses on such a body, so mass, centre of mass and inertia tensor are
    merged by hand (parallel-axis theorem).  Call mujoco.mj_setConst afterwards."""
    m0 = float(m.body_mass[body_id])
    c0 = m.body_ipos[body_id].copy()
    R0 = np.zeros(9)
    mujoco.mju_quat2Mat(R0, m.body_iquat[body_id])
    R0 = R0.reshape(3, 3)
    I0 = R0 @ np.diag(m.body_inertia[body_id]) @ R0.T
    ct = np.asarray(pos, dtype=float)
    a, b, c = half
    It = np.diag([mass / 3 * (b * b + c * c), mass / 3 * (a * a + c * c), mass / 3 * (a * a + b * b)])
    mt = m0 + mass
    com = (m0 * c0 + mass * ct) / mt

    def shifted(I, mass_, d):
        return I + mass_ * ((d @ d) * np.eye(3) - np.outer(d, d))

    I = shifted(I0, m0, c0 - com) + shifted(It, mass, ct - com)
    w, V = np.linalg.eigh(I)
    if np.linalg.det(V) < 0:
        V[:, 2] *= -1
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, V.reshape(-1))
    m.body_mass[body_id] = mt
    m.body_ipos[body_id] = com
    m.body_inertia[body_id] = w
    m.body_iquat[body_id] = q


class G1Env:
    def __init__(self, scene="scene_dock.xml"):
        cfg = yaml.safe_load(open(RL_ROOT / "deploy/deploy_mujoco/configs/g1.yaml"))
        self.kps = np.array(cfg["kps"], dtype=np.float32)
        self.kds = np.array(cfg["kds"], dtype=np.float32)
        self.default_angles = np.array(cfg["default_angles"], dtype=np.float32)
        self.cmd_scale = np.array(cfg["cmd_scale"], dtype=np.float32)
        self.ang_vel_scale = cfg["ang_vel_scale"]
        self.dof_pos_scale = cfg["dof_pos_scale"]
        self.dof_vel_scale = cfg["dof_vel_scale"]
        self.action_scale = cfg["action_scale"]
        self.num_actions, self.num_obs = cfg["num_actions"], cfg["num_obs"]
        self.policy_path = str(RL_ROOT / "deploy/pre_train/g1/motion.pt")

        self.m = mujoco.MjModel.from_xml_path(str(HERE / scene))
        self.m.opt.timestep = DT
        self.d = mujoco.MjData(self.m)
        self.pelvis = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.imu_site = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "mid360_imu")
        self.imu_lever = tuple(float(v) for v in self.m.site_pos[self.imu_site][:2])  # head sensor, pelvis frame (x, y)
        self._mass0 = (float(self.m.body_mass[self.pelvis]), self.m.body_ipos[self.pelvis].copy(),
                       self.m.body_inertia[self.pelvis].copy(), self.m.body_iquat[self.pelvis].copy())
        # Joints beyond the 12 legs (23-DoF body: waist + arms) are not driven by the policy: PD hold at `hold_target`, gains from
        # Unitree's own real-robot deployment (deploy_real/configs/g1.yaml, matched by joint name).  The 12-DoF model has none.
        n = self.num_actions
        assert self.m.nu >= n
        real = yaml.safe_load(open(RL_ROOT / "deploy/deploy_real/configs/g1.yaml"))
        names29 = ["waist_yaw", "waist_roll", "waist_pitch"] + [f"{s}_{j}" for s in ("left", "right") for j in
                  ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]
        gains = {f"{k}_joint": (kp, kd) for k, kp, kd in zip(names29, real["arm_waist_kps"], real["arm_waist_kds"])}
        jid = [int(self.m.actuator_trnid[i, 0]) for i in range(self.m.nu)]
        self.leg_qadr = np.array([self.m.jnt_qposadr[j] for j in jid[:n]])
        assert np.array_equal(self.leg_qadr, np.arange(7, 7 + n)), "the 12 leg joints must come first"
        self.hold_qadr = np.array([self.m.jnt_qposadr[j] for j in jid[n:]], dtype=int)
        self.hold_vadr = np.array([self.m.jnt_dofadr[j] for j in jid[n:]], dtype=int)
        hold_names = [mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in jid[n:]]
        self.hold_kp = np.array([gains[h][0] for h in hold_names], dtype=np.float64)
        self.hold_kd = np.array([gains[h][1] for h in hold_names], dtype=np.float64)
        self.hold_names = hold_names
        self.hold_target = np.zeros(len(hold_names))         # the zero pose is the pose the 12-DoF model's fused arms have
        self.hold_tau = np.zeros(len(hold_names))            # torque feed-forward on top of the PD (the `tau` field of a real G1 motor command)
        self.hold_dq = np.zeros(len(hold_names))             # wanted joint speeds (its `dq` field) for the next step only: with 0 the damping holds back an arm that follows something
        self.hold_dq_sent = np.zeros(len(hold_names))        # those of the last step
        self.obs = np.zeros(self.num_obs, dtype=np.float32)
        self.tick = 0
        self.tote_kg = 0.0

    # ---- lifecycle -------------------------------------------------------------------
    def set_tote(self, tote_kg, tote_pos=TOTE_POS):
        """Set the payload (0 = empty hands) from the unloaded model.  Safe while running (picking / placing a tote):
        only the mass properties change.  Do NOT call mj_setConst for that: it resets qpos to qpos0 (checked: with
        qpos/qvel restored afterwards the trajectory is bit-identical to not calling it)."""
        m = self.m
        mass, ipos, inertia, iquat = self._mass0
        m.body_mass[self.pelvis], m.body_ipos[self.pelvis] = mass, ipos
        m.body_inertia[self.pelvis], m.body_iquat[self.pelvis] = inertia, iquat
        if tote_kg > 0:
            add_payload(m, self.pelvis, tote_kg, tote_pos, TOTE_HALF)
        self.tote_kg = tote_kg

    def reset(self, x=0.0, y=0.0, yaw=0.0, tote_kg=0.0, tote_pos=TOTE_POS):
        m, d = self.m, self.d
        self.set_tote(tote_kg, tote_pos)

        mujoco.mj_resetData(m, d)
        mujoco.mj_setConst(m, d)
        d.qpos[0:3] = (x, y, 0.80)
        d.qpos[3:7] = quat_from_yaw(yaw)
        d.qpos[7:7 + self.num_actions] = self.default_angles
        d.qpos[self.hold_qadr] = self.hold_target
        mujoco.mj_forward(m, d)
        self.policy = torch.jit.load(self.policy_path)      # fresh LSTM state
        self.action = np.zeros(self.num_actions, dtype=np.float32)
        self.target = self.default_angles.copy()
        self.tick = 0
        self.hold_dq[:] = self.hold_dq_sent[:] = 0.0
        self.clock_rate, self.clock_shift = 1.0, 0.0         # gait clock the policy reads: how fast it runs (trained with 1.0 only), how far it is ahead of the time [s]
        return self

    # ---- one 50 Hz step --------------------------------------------------------------
    def step(self, cmd, on_substep=None):
        """Advance 0.02 s with base velocity command cmd = [vx, vy, wz] (body frame).
        on_substep(i), if given, is called after each of the DECIMATION physics steps (i = 0..7): a sensor that
        samples faster than the policy (a lidar casting rays every 2.5 ms) hooks in here."""
        d = self.d
        n = self.num_actions
        phase = ((self.tick * POLICY_DT + self.clock_shift) % GAIT_PERIOD) / GAIT_PERIOD
        o = self.obs
        o[:3] = d.qvel[3:6] * self.ang_vel_scale
        o[3:6] = gravity_orientation(d.qpos[3:7])
        o[6:9] = np.asarray(cmd, dtype=np.float32) * self.cmd_scale
        o[9:9 + n] = (d.qpos[7:7 + n] - self.default_angles) * self.dof_pos_scale
        o[9 + n:9 + 2 * n] = d.qvel[6:6 + n] * self.dof_vel_scale
        o[9 + 2 * n:9 + 3 * n] = self.action
        o[9 + 3 * n:9 + 3 * n + 2] = (math.sin(2 * math.pi * phase), math.cos(2 * math.pi * phase))
        with torch.no_grad():
            self.action = self.policy(torch.from_numpy(o).unsqueeze(0)).numpy().squeeze()
        self.target = self.action * self.action_scale + self.default_angles
        for i in range(DECIMATION):
            d.ctrl[:n] = (self.target - d.qpos[7:7 + n]) * self.kps + (0.0 - d.qvel[6:6 + n]) * self.kds
            if len(self.hold_qadr):
                d.ctrl[n:] = (self.hold_target - d.qpos[self.hold_qadr]) * self.hold_kp + (self.hold_dq - d.qvel[self.hold_vadr]) * self.hold_kd + self.hold_tau
            mujoco.mj_step(self.m, d)
            if on_substep is not None:
                on_substep(i)
        self.tick += 1
        self.clock_shift += (self.clock_rate - 1.0) * POLICY_DT
        self.hold_dq_sent, self.hold_dq = self.hold_dq, np.zeros(len(self.hold_dq))

    # ---- true state (oracle) ---------------------------------------------------------
    @property
    def t(self):
        return self.tick * POLICY_DT

    @property
    def pose(self):
        """Pelvis (x, y, yaw) in the world frame."""
        return float(self.d.qpos[0]), float(self.d.qpos[1]), yaw_of(self.d.qpos[3:7])

    @property
    def imu_pose(self):
        """(x, y, yaw) of the head-mounted Mid-360 IMU site: what a SLAM stack on the head actually localizes."""
        mujoco.mj_kinematics(self.m, self.d)             # site poses are stale right after mj_step
        R = self.d.site_xmat[self.imu_site].reshape(3, 3)
        p = self.d.site_xpos[self.imu_site]
        return float(p[0]), float(p[1]), math.atan2(R[1, 0], R[0, 0])

    @property
    def body_velocity(self):
        """Pelvis (vx, vy, wz) in the yaw-aligned body frame."""
        yaw = yaw_of(self.d.qpos[3:7])
        c, s = math.cos(yaw), math.sin(yaw)
        wx, wy = self.d.qvel[0], self.d.qvel[1]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, self.d.qpos[3:7])
        wz = float((R.reshape(3, 3) @ self.d.qvel[3:6])[2])
        return float(c * wx + s * wy), float(-s * wx + c * wy), wz

    @property
    def fell(self):
        return bool(self.d.qpos[2] < FALL_HEIGHT)

    @property
    def joints(self):
        return self.d.qpos[7:7 + self.num_actions].copy()


if __name__ == "__main__":  # smoke test: stand for 8 s, then walk forward for 8 s with a 3 kg tote
    import time
    env = G1Env()
    for kg in (0.0, 3.0):
        env.reset(tote_kg=kg)
        t0 = time.time()
        for _ in range(int(8 / POLICY_DT)):
            env.step((0.0, 0.0, 0.0))
        p_stand = env.pose
        for _ in range(int(8 / POLICY_DT)):
            env.step((0.4, 0.0, 0.0))
        p_walk = env.pose
        print(f"tote {kg:.0f} kg: mass {env.m.body_mass[env.pelvis]:.2f} kg  stand pose {np.round(p_stand, 3)}  "
              f"after 8 s at 0.4 m/s {np.round(p_walk, 3)}  fell={env.fell}  ({16 / (time.time() - t0):.1f}x real time)")
