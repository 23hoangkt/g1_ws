#!/usr/bin/env python3
"""Fast closed-loop test of the moving-obstacle avoidance, without ROS: the real physics (23-DoF G1 carrying the 3 kg tote), the simulated Mid-360 and the real
patrol of the worker (Floor 1) / rolling cart (Floor 2) of the two-storey scene, which cross the robot's path, or (floor 3) of the worker in the hallway of the
multi-room scene, who walks along it.  Each is started at every moment of their patrol cycle.  Pose = truth and path = A* on the static map, so this
measures the avoidance only; the whole stack (FAST-LIO2 + Nav2) is checked with arms_mission.py --batch --dynamic.

  dynamic_bench.py --guard old|new --n 24 --workers 8 [--vary]       --vary: random actor speed (0.35-0.9 m/s) and dwell (1-8 s), other seeds
"""
import argparse
import dataclasses
import json
import math
import os
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from arm_place import CARRY_BIAS

BIAS = CARRY_BIAS
LEGS = {  # floor: (start pose, goal, actor); 3 = the hallway of the multi-room scene
    1: ((-4.6, 1.75, math.pi), (-9.7, 5.0), "dyn_worker_1"),
    2: ((-7.9, 6.9, 0.7), (-1.5, 8.2), "dyn_cart_1"),
    3: ((-4.6, 2.0, math.pi), (-4.6, 8.2), "dyn_worker_1"),
    4: ((-7.2, 5.6, 1.5), (-1.5, 8.2), "dyn_cart_1"),            # through the door into room 2, where the cart crosses 2 m behind it: in view from the door on, standing or not
    5: ((-7.2, 5.6, 1.5), (-1.5, 8.2), "dyn_cart_1"),            # ... and a cart that goes along the wall just behind that door, out of view until it is there
}
DEP = {4: (10.5, 14.0), 5: (8.0, 12.0)}                             # s: when the cart behind the door sets off: while the robot is on its last metre before the cart's line
LINES = {5: ((-4.9, 5.0), (-4.9, 9.6))}                          # patrols that are not the scene's own
PATH_4 = [(-7.2, 5.6), (-7.15, 7.0), (-6.8, 7.75), (-6.3, 8.1), (-5.5, 8.22), (-3.8, 8.42), (-2.5, 8.3), (-1.5, 8.2)]      # as recorded in mission #90
PATH_3 = [(-4.6, 2.0), (-6.2, 1.9), (-6.7, 2.4), (-7.2, 3.1), (-7.25, 5.2), (-7.1, 7.0), (-6.3, 8.1), (-4.6, 8.2)]     # as Nav2 plans it: 0.75 m beside the worker's line
_env = {}


class Nav2Like:
    """The speeds Nav2 really asks for (nav2_g1_params.yaml: rotation shim + regulated pure pursuit), without ROS: 0.36 m/s, less in a bend (radius < 0.9 m) and down to
    0.12 m/s over the last 0.8 m.  The guard once took the robot to walk at a steady 0.34 m/s; behind the bend in front of the elevator it crept, on the worker's line."""

    def __init__(self, pf, bias):
        self.pf, self.bias, self.turning, self.cmd = pf, np.array(bias), False, np.array(bias, dtype=float)

    def step(self, pose):
        pf, (x, y, yaw) = self.pf, pose
        pf.s = pf._project(x, y)
        rest = pf.length - pf.s
        tx, ty = pf.point_at(pf.s + 0.65)
        c, s = math.cos(yaw), math.sin(yaw)
        lx, ly = c * (tx - x) + s * (ty - y), -s * (tx - x) + c * (ty - y)
        ang = math.atan2(ly, lx)
        self.turning = abs(ang) > (0.15 if self.turning else 0.55)
        if self.turning:
            v, w = 0.0, math.copysign(0.45, ang)
        else:
            k = 2.0 * ly / max(lx * lx + ly * ly, 1e-3)
            v = max(0.36 * min(1.0, 1.0 / max(abs(k), 1e-3) / 0.9), 0.15)
            v = min(v, max(0.36 * rest / 0.8, 0.12)) if rest < 0.8 else v
            w = v * k
        self.cmd = np.array([v, 0.0, w]) + self.bias
        return tuple(self.cmd), rest < 0.42


def trial(job):
    BIAS = job.get("bias", CARRY_BIAS)
    import mujoco
    import arms_mission as A
    import layout_multiroom as LMR
    import layout_multistory as LMS
    import vision_study as V
    from arm_place import FFDock, PLACE_PARAMS
    from dock_domain import Goal, Params
    from dock_env import POLICY_DT
    import dynamic_avoid as DA
    from dynamic_avoid import ReactiveAvoid, actors_for_scene, filter_dynamic_points
    from lidar_model import LidarSim
    from mission_domain import FollowParams, GridMap, PathFollower, plan
    scene = "multiroom" if job["floor"] >= 3 else "multistory"
    if scene not in _env:
        _env[scene] = A.make_env(scene)
    env = _env[scene]
    m, d = env.m, env.d
    floor, t0, guard, speed, dwell = job["floor"], job["t0"], job["guard"], job.get("speed"), job.get("dwell")
    (sx, sy, syaw), goal, actor_name = LEGS[floor]
    z0 = LMS.Z_FLOOR2 if floor == 2 else 0.0
    env.reset(sx, sy, syaw, tote_kg=3.0)
    d.qpos[2] += z0
    d.qpos[env.tote_qadr + 2] += z0
    d.mocap_pos[env.support_mocap] = (5.0, 5.0, -1.0)
    act = {a.body_name: a for a in actors_for_scene(scene)}
    ids = {n: int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)]) for n in (*act, "unmapped_block_1", "unmapped_block_2")
           if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) >= 0}
    for i in ids.values():
        d.mocap_pos[i] = (0.0, 0.0, -5.0)
    a = act[actor_name]
    if job["floor"] in LINES:
        a = dataclasses.replace(a, p0=LINES[job["floor"]][0], p1=LINES[job["floor"]][1])
    if speed is not None:
        a = dataclasses.replace(a, speed=speed, dwell_s=dwell, **(dict(phase0=0.0) if job["floor"] >= 4 else {}))
    period = 2.0 * (math.dist(a.p0, a.p1) / a.speed + a.dwell_s)
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, actor_name)
    ag = {g for g in range(m.ngeom) if m.geom_bodyid[g] == bid and m.geom_contype[g]}
    robot = [g for g in range(m.ngeom) if m.body_weldid[m.geom_bodyid[g]] != 0 and m.geom_contype[g] and m.body_mocapid[m.geom_bodyid[g]] < 0]
    d.mocap_pos[ids[actor_name]] = a.pos_at(t0 * period)
    mujoco.mj_forward(m, d)
    lidar = LidarSim(m, d, seed=int(1000 * t0) + 7)
    fps = {1: LMS.footprints_f1, 2: LMS.footprints_f2}.get(floor, LMR.footprints)()
    room = {1: LMS.ROOM_F1, 2: LMS.ROOM_F2}.get(floor, LMR.ROOM)
    path = plan(GridMap(room, fps, res=0.1, inflate=0.8), (sx, sy), goal)
    if floor == 3:
        path = np.array(PATH_3)
    if floor >= 4:
        path = np.array(PATH_4)
    pf = PathFollower(path, FollowParams(vmax=0.36), dt=POLICY_DT, bias=BIAS)
    walk = Nav2Like(pf, BIAS) if job.get("nav", True) else pf
    g_new = DA.MoverGuard(fps, room) if guard == "new" else None
    g_old = ReactiveAvoid() if guard == "old" else None
    hold, prev = None, np.array(BIAS)
    out = dict(job, ok=False, why="", hit=None, sep=9.0, t=None, modes=[], trace=[])
    lim = np.array([0.02, 0.02, 0.04])
    for k in range(int(110.0 / POLICY_DT)):
        ap = a.pos_at(t0 * period + env.t)
        d.mocap_pos[ids[actor_name]] = ap
        p = env.pose
        if k % 5 == 0:
            _, P = V.lidar_frame(lidar, k)
            pts = filter_dynamic_points(P, z0, fps, room)
            if g_old is not None:
                was, mode = g_old.mode, g_old.update(env.t, pts, p)
                if mode == "yield" and was != "yield":
                    hold = FFDock(env, Goal(*p), "pi_avg", Params(**PLACE_PARAMS), dt=POLICY_DT)
                elif mode != "yield":
                    hold = None
            elif g_new is not None:
                mode = g_new.update(env.t, pts, p, DA.path_from_here(pf.path, p))
                if mode == "hold" and hold is None:
                    hold = FFDock(env, Goal(*p), "pi_avg", Params(**PLACE_PARAMS), dt=POLICY_DT)
                elif mode != "hold":
                    hold = None
            else:
                mode = "clear"
            if not out["modes"] or out["modes"][-1][1] != mode:
                out["modes"].append((round(env.t, 1), mode))
        cmd, done = walk.step(p)
        if hold is not None:
            walk.cmd = prev.copy()
            raw = np.array(hold.step(p))
        elif g_old is not None:
            raw = np.array(g_old.filter_cmd(cmd, BIAS))
        elif g_new is not None:
            raw = np.array(g_new.filter_cmd(cmd, BIAS, p))
        else:
            raw = np.array(cmd)
        prev = prev + np.clip(raw - prev, -lim, lim)
        env.step(tuple(prev))
        if k % 5 == 0:
            fromto = np.zeros(6)
            near = math.hypot(ap[0] - p[0], ap[1] - p[1])
            if near < 1.6:
                sep = min(mujoco.mj_geomDistance(m, d, r, q, 1.0, fromto) for r in robot for q in ag)
                out["sep"] = min(out["sep"], float(sep))
            if k % 10 == 0:
                out["trace"].append((round(env.t, 2), *[round(float(v), 3) for v in p], round(ap[0], 3), round(ap[1], 3), mode,
                                     {k_: round(v_, 2) for k_, v_ in g_new.gaps.items()} if g_new is not None else None, [(*[round(float(v), 2) for v in tr.x], tr.mover, round(tr.r, 2)) for tr in g_new.tracks] if g_new is not None else None))
        if out["hit"] is None:
            for c in d.contact[:d.ncon]:
                if (c.geom1 in ag) != (c.geom2 in ag):
                    o = c.geom2 if c.geom1 in ag else c.geom1
                    b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[o])
                    if m.geom_bodyid[o] != 0:
                        out["hit"] = (round(env.t, 1), b, mode)
                        break
        if d.qpos[2] - z0 < 0.45:
            out["why"] = "fell"
            break
        if done:
            out["t"] = round(env.t, 1)
            break
    else:
        out["why"] = "timeout"
    if out["hit"]:
        out["why"] = f"touched by the {actor_name[4:]} at t={out['hit'][0]} ({out['hit'][1]}, mode {out['hit'][2]})" + (", fell" if out["why"] == "fell" else "")
    out["ok"] = not out["why"]
    return out


def path_ahead(pf, step=0.1, length=4.0):
    return np.array([pf.point_at(pf.s + s) for s in np.arange(0.0, length, step)])


def jobs_for(guard, n, vary=False, floors=(1, 2), seed=5, speed=(0.35, 0.9), dwell=(1.0, 8.0)):
    rng = np.random.default_rng(seed)
    J = []
    for f in floors:
        for i in range(n):
            j = dict(floor=f, t0=i / n, guard=guard)
            if vary:
                j.update(t0=float(rng.uniform()), speed=float(rng.uniform(*speed)), dwell=float(rng.uniform(*dwell)))
            if f >= 4:                                              # it stands (at either end) and sets off while the robot is on its way through the door
                v, w = j.get("speed", 0.6), j.get("dwell", 5.0)
                go = (3.8 if f == 4 else 4.6) / v
                j["dep"] = float(rng.uniform(*DEP[f]))
                j.update(speed=v, dwell=w, t0=float((((go + w) * (i % 2) - j["dep"]) / (2.0 * (go + w))) % 1.0))
            J.append(j)
    return J


def report(R, verbose=True):
    for f in sorted({r["floor"] for r in R}):
        Q = [r for r in R if r["floor"] == f]
        T = [r["t"] for r in Q if r["t"]]
        print(f"floor {f} ({ {1: 'worker', 2: 'cart', 3: 'worker walking along the hallway', 4: 'cart in view behind the door', 5: 'cart along the wall behind the door'}[f]}): ok {sum(r['ok'] for r in Q)}/{len(Q)}  touched {sum(bool(r['hit']) for r in Q)}  fell {sum('fell' in r['why'] for r in Q)}  "
              f"timeout {sum(r['why'] == 'timeout' for r in Q)}  closest gap median {np.median([r['sep'] for r in Q]):.2f} min {min(r['sep'] for r in Q):.2f} m  leg time median {np.median(T) if T else float('nan'):.0f} s max {max(T, default=0):.0f}")
        for r in Q:
            if verbose and not r["ok"]:
                print(f"   t0={r['t0']:.3f}" + (f" v={r['speed']:.2f} dwell={r['dwell']:.1f}" if r.get("speed") else "") + f" {r['why']}  gap {r['sep']:.2f}  modes {r['modes'][-6:]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--guard", default="new", choices=("new", "old", "none"))
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--vary", action="store_true")
    ap.add_argument("--speed", type=float, nargs=2, default=(0.35, 0.9), help="with --vary: range of the actor speeds [m/s]")
    ap.add_argument("--dwell", type=float, nargs=2, default=(1.0, 8.0), help="with --vary: range of its stops at the ends [s]; --speed 0.75 1.0 --dwell 0.8 1.8 is the hard set")
    ap.add_argument("--floors", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import multiprocessing as mp
    J, t = jobs_for(a.guard, a.n, a.vary, a.floors, a.seed, a.speed, a.dwell), time.time()
    with mp.get_context("spawn").Pool(a.workers) as p:
        R = p.map(trial, J, chunksize=1)
    print(f"guard {a.guard}, {len(R)} encounters{' (random actor speed / dwell)' if a.vary else ''}, {time.time() - t:.0f} s")
    report(R)
    if a.out:
        json.dump(R, open(a.out, "w"))


if __name__ == "__main__":
    main()
