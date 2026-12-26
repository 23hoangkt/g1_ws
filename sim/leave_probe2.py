import math
import numpy as np
import arm_reach as A
import arm_pick as P
from dock_domain import DockController, Goal, Params
from dock_env import POLICY_DT


def run(z, wz_max, kp, ki, secs=30.0):
    env = A.CarryEnv(tote_rel=(0.28, 0.0, z))
    env.reset(0.0, 0.0, 0.0, tote_kg=3.0)
    ctrl = DockController(Goal(0, 0, 0), "pi_avg", Params(i_max=0.45, vlim0=0.4), dt=POLICY_DT)
    ctrl.i[:] = P.FF_CARRY
    cmds = []
    for _ in range(int(25 / POLICY_DT)):
        c = ctrl.step(env.pose); cmds.append(c); env.step(c)
    bias = np.mean(np.array(cmds[-100:])[:, :2], axis=0)
    x0, y0, _ = env.pose
    t = P.TurnCtrl(x0, y0, bias, wz_max=wz_max, kp=kp)
    acc = np.zeros(2)
    out = []
    for k in range(int(secs / POLICY_DT)):
        x, y, yaw = env.pose
        c = t.step(env.pose)
        # world-frame integral of the position error, rotated into the body frame
        ex, ey = x0 - x, y0 - y
        acc = np.clip(acc + ki * np.array([ex, ey]) * POLICY_DT, -0.4, 0.4)
        cy, sy = math.cos(yaw), math.sin(yaw)
        ib = np.array([cy * acc[0] + sy * acc[1], -sy * acc[0] + cy * acc[1]])
        env.step((c[0] + ib[0], c[1] + ib[1], c[2]))
        if env.fell: return None
        if k % 150 == 0: out.append((env.t, x - x0, y - y0, math.degrees(yaw)))
    return bias, out


for z in (0.22, 0.29):
    for wz, kp, ki in ((0.5, 0.8, 0.0), (0.3, 1.5, 0.0), (0.3, 1.5, 0.5)):
        r = run(z, wz, kp, ki)
        if r is None: print(z, wz, kp, ki, "FELL"); continue
        bias, out = r
        offs = [(abs(o[1]) + abs(o[2])) for o in out]
        print(f"z {z} wz_max {wz} kp {kp} ki {ki}: bias {np.round(bias, 2)}  final yaw {out[-1][3]:+.0f} deg, max offset from start {max(math.hypot(o[1], o[2]) for o in out):.2f} m, final offset ({out[-1][1]:+.2f},{out[-1][2]:+.2f})")
