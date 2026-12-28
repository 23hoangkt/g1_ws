"""The 14 encounters behind door 2 that some version of the guard ever failed or passed closer than 0.3 m, each with the cart setting off at five moments 0.75 s apart (70 runs, ~2.5 min, no ROS):
replay_door.py [WORKERS] [SIM_DIR]     SIM_DIR: the code to run (default: this project)"""
import json, multiprocessing as mp, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, sys.argv[2] if len(sys.argv) > 2 else str(HERE.parent.parent))
import dynamic_bench as B

if __name__ == "__main__":
    L = []
    for j in json.load(open(HERE / "door_encounters.json")):
        go = (3.8 if j["floor"] == 4 else 4.6) / j["speed"]
        L += [dict(j, t0=(j["t0"] + dt / (2 * (go + j["dwell"]))) % 1.0, dt=dt) for dt in (-1.5, -0.75, 0.0, 0.75, 1.5)]
    with mp.get_context("spawn").Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as p:
        R = p.map(B.trial, L, chunksize=1)
    print(f"ok {sum(r['ok'] for r in R)}/{len(R)}, closest {min(r['sep'] for r in R):.2f} m, closer than 0.3 m: {sum(r['sep'] < 0.3 for r in R)}")
    for r in R:
        if not r["ok"] or r["sep"] < 0.3:
            print(r["floor"], f"t0={r['t0']:.3f} dt={r['dt']:+.2f} v={r['speed']:.2f} dwell={r['dwell']:.1f} gap {r['sep']:.2f}", r["why"], r["modes"][-6:])
