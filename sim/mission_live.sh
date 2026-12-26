#!/usr/bin/env bash
# Watch one tote run (dock A, pick, walk to B, dock, place) with FAST-LIO + ICP in the loop (MuJoCo window + RViz).
# Arguments go to mission_live.py:
#   sim/mission_live.sh --idx 5                        FAST-LIO + ICP + re-anchoring at A (the design)
#   sim/mission_live.sh --idx 5 --no-anchor            ... without re-anchoring: the 1 deg alignment error is 15 cm at B
#   sim/mission_live.sh --idx 5 --no-ff                ... and the robot lunges toward the rack when it takes the tote
#   sim/mission_live.sh --kind lio --idx 5             FAST-LIO alone
#   sim/mission_live.sh --cam top                      a fixed view of the whole warehouse from above
WS=/home/kt/humanoid/slam_ws
source /opt/ros/humble/setup.bash; source $WS/install/setup.bash
export PYTHONPATH=$WS/venv/lib/python3.10/site-packages:$PYTHONPATH
exec $WS/venv/bin/python $WS/sim/mission_live.py "$@"
