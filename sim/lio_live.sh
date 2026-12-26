#!/usr/bin/env bash
# Watch one docking trial with real FAST-LIO in the loop (MuJoCo window + RViz).  Arguments go to lio_live.py:
#   sim/lio_live.sh --idx 5 --kg 3                         FAST-LIO + ICP, the nominal alignment error (3 cm, 1 deg)
#   sim/lio_live.sh --cell lio --idx 5                     FAST-LIO alone: it stops where its pose says, not where the rack is
#   sim/lio_live.sh --eps-pos 0.08 --eps-yaw 3 --gate 0.3  a poor alignment error: the blue disc visibly misses the robot
WS=/home/kt/humanoid/slam_ws
source /opt/ros/humble/setup.bash; source $WS/install/setup.bash
export PYTHONPATH=$WS/venv/lib/python3.10/site-packages:$PYTHONPATH
exec $WS/venv/bin/python $WS/sim/lio_live.py "$@"
