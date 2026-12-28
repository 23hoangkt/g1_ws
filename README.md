# slam_ws: Unitree G1 carrying a tote between two racks, in simulation

A G1 humanoid (23 joints) picks a 3 kg tote from Rack A, walks through a multi-room or two-floor factory with moving people and carts, and places the tote on Rack B.
MuJoCo + ROS 2 Humble: FAST-LIO2 on a simulated Livox Mid-360, Nav2, and a simulated D435 camera that reads AprilTags.

Everything here is **simulation**; nothing has been run on a real robot. Measurements, limitations and approaches that were tried and dropped are in [CLAUDE.md](CLAUDE.md) (working notes, in Vietnamese).

## Watch it live

```bash
sim/arms_mission_live.sh --scene multiroom --localize --nav2 --dynamic --speed 2.0 --cam track
```

This opens MuJoCo and RViz side by side. The RViz panel "D435 + AprilTags" shows what the robot's camera sees and which tags it reads.

## Tests

```bash
venv/bin/python -m pytest sim/test_*.py
```

## Requirements (not in this repository)

Some paths in the code are hard-coded to `/home/kt/humanoid/slam_ws`: change them if you put the workspace somewhere else.

| What | Where it goes | Commit used |
|---|---|---|
| [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) (walking policy, G1 model and meshes) | `../unitree_rl_gym` | `276801e` |
| [FAST_LIO](https://github.com/hku-mars/FAST_LIO), branch `ROS2`, with its submodule | `src/FAST_LIO` | `cc3c9e8` |
| [livox_ros_driver2](https://github.com/Livox-SDK/livox_ros_driver2) | `src/livox_ros_driver2` | `2144554` |
| [Livox-SDK2](https://github.com/Livox-SDK/Livox-SDK2) | `third_party/Livox-SDK2` | `c0796f0` |

Ubuntu 22.04, ROS 2 Humble, Nav2, the system's OpenCV; Python 3.10 in `venv/` with mujoco 3.17.0, torch 2.14.1 (CPU), numpy 1.26.4 and scipy 1.11.4.

ROS bags, traces and logs of single trials (about 1.6 GB) are not included; `sim/results/` holds the aggregated results only.

The robot model in `sim/*.xml` is based on Unitree's `g1_description` (BSD-3-Clause: [licenses/unitree_rl_gym.txt](licenses/unitree_rl_gym.txt)).
