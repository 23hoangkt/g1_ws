#!/usr/bin/env python3
"""Make sim/fastlio_sim.rviz from FAST_LIO's stock RViz config, tuned for the room scene:
current scan in yellow, accumulated map coloured by height, trajectory, view centred on the room."""
import yaml

SRC = "/home/kt/humanoid/slam_ws/install/fast_lio/share/fast_lio/rviz/fastlio.rviz"
DST = "/home/kt/humanoid/slam_ws/sim/fastlio_sim.rviz"

cfg = yaml.safe_load(open(SRC))
vm = cfg["Visualization Manager"]
for d in vm["Displays"]:
    n = d["Name"]
    if n in ("TF", "Odometry", "CloudEffected"):
        d["Enabled"] = False
        d["Value"] = False
    elif n == "CloudRegistered":          # what the lidar sees right now
        d["Decay Time"] = 0.4
        d["Color Transformer"] = "FlatColor"
        d["Color"] = "255; 220; 0"
        d["Size (m)"] = 0.04
    elif n == "CloudMap":                 # the map FAST-LIO has built so far
        d["Size (m)"] = 0.03
cur = vm["Views"]["Current"]
cur.update({"Distance": 20.0, "Pitch": 1.05, "Yaw": 0.8,
            "Focal Point": {"X": 4.0, "Y": 3.0, "Z": -1.0}})
yaml.safe_dump(cfg, open(DST, "w"), sort_keys=False)
print("wrote", DST)
