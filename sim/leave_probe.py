"""Probe: can the carrying robot turn 180 degrees on the spot and walk away, with a drift-cancelling bias (like Step 4's PathFollower.bias)?"""
import math, sys
import numpy as np
import arm_reach as A
from dock_env import POLICY_DT


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def run(z, wz_max=0.5, kp=0.8, secs=40.0, bias_scale=1.0, verbose=True):
    env = A.CarryEnv(tote_rel=(0.28, 0.0, z))
    env.reset(0.0, 0.0, 0.0, tote_kg=3.0)
    for _ in range(int(3 / POLICY_DT)):
        env.step((0, 0, 0))
    # calibrate the forward drift (body frame) at command 0 over 2 s
    p0 = np.array(env.pose[:2]); 
    for _ in range(int(2 / POLICY_DT)):
        env.step((0, 0, 0))
    v0 = (np.array(env.pose[:2]) - p0) / 2.0
    c, s = math.cos(env.pose[2]), math.sin(env.pose[2])
    vb = np.array([c * v0[0] + s * v0[1], -s * v0[0] + c * v0[1]])
    bias = -bias_scale * vb / 0.8
    x0, y0, yaw0 = env.pose
    if verbose:
        print(f"z {z}: drift at cmd 0 (body) {vb.round(3)} m/s -> bias {bias.round(3)}")
    trace = []
    for k in range(int(secs / POLICY_DT)):
        x, y, yaw = env.pose
        ew = wrap(math.pi - yaw)
        ex, ey = x0 - x, y0 - y                      # hold the start position while turning
        c, s = math.cos(yaw), math.sin(yaw)
        bx, by = c * ex + s * ey, -s * ex + c * ey
        wz = float(np.clip(1.5 * ew, -wz_max, wz_max))
        cmd = (float(np.clip(bias[0] + kp * bx, -0.7, 0.7)), float(np.clip(bias[1] + kp * by, -0.4, 0.4)), wz)
        env.step(cmd)
        if env.fell:
            print("  FELL"); return None
        if k % 100 == 0:
            trace.append((env.t, x - x0, y - y0, math.degrees(yaw)))
    if verbose:
        for t, dx, dy, yw in trace:
            print(f"   t {t:5.1f} offset ({dx:+.2f}, {dy:+.2f}) yaw {yw:+7.1f} deg")
    return trace


if __name__ == "__main__":
    for z in (0.22, 0.29):
        run(z)
