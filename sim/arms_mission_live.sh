#!/usr/bin/env bash
# Watch the full 23-DoF humanoid warehouse mission with REAL FAST-LIO2 Localization (per-floor .pcd) + REAL ROS 2 Nav2 + MuJoCo + AprilTags!
#   sim/arms_mission_live.sh --scene multistory --localize --nav2 --blocked --shift-b 0.10 -0.10 4.0  # FULL industrial stack!
#   sim/arms_mission_live.sh --scene multistory --localize --nav2 --dynamic --shift-b 0.10 -0.10 4.0
#   sim/arms_mission_live.sh --scene multiroom --localize --nav2 --shift-b 0.10 -0.10 4.0
WS=/home/kt/humanoid/slam_ws
source /opt/ros/humble/setup.bash
source "$WS/install/setup.bash"
export PYTHONPATH="$WS/venv/lib/python3.10/site-packages:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec "$WS/venv/bin/python" -u "$WS/sim/arms_mission.py" --slam --viewer --rviz "$@"
