#!/usr/bin/env bash
# Watch one tote run WITH EYES (MuJoCo window + RViz): look at the shelf, take the tote, walk, look, find a free slot, place it.
#   sim/vision_live.sh --idx 1                        the head Mid-360 looks (trial 1: two free slots at B)
#   sim/vision_live.sh --idx 2                        rack B is full: the robot brings the tote back (stops, does not force it in)
#   sim/vision_live.sh --idx 0                        the tote the order asks for is not on the shelf: the robot says so and stops
#   sim/vision_live.sh --idx 1 --sensor none          blind: nominal slots; it puts the tote on top of one that is taken
#   sim/vision_live.sh --idx 1 --sensor d435_urdf     the D435 where the URDF mounts it cannot see the chest-level slots
#   sim/vision_live.sh --idx 1 --sensor d435_20       the same camera pitched 20 deg down can
WS=/home/kt/humanoid/slam_ws
source /opt/ros/humble/setup.bash; source $WS/install/setup.bash
export PYTHONPATH=$WS/venv/lib/python3.10/site-packages:$PYTHONPATH
exec $WS/venv/bin/python $WS/sim/vision_live.py "$@"
