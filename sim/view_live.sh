#!/usr/bin/env bash
# Live view of the SLAM side: FAST-LIO + RViz replaying a recorded bag on the sim clock.
# RViz stays open after the replay so you can inspect the finished map; close it to quit.
# Usage: view_live.sh [bag_dir]        (needs a display: DISPLAY must be set)
HERE=$(cd "$(dirname "$0")" && pwd)
BAG=$(realpath "${1:-$HERE/bags/g1_room_v2}")
WS=/home/kt/humanoid/slam_ws
source /opt/ros/humble/setup.bash; source $WS/install/setup.bash
mkdir -p "$HERE/results"

cleanup() {
  kill -INT $LIO 2>/dev/null
  pkill -KILL -f "install/fast_lio/lib/fast_lio/fastlio_mapping" 2>/dev/null  # it can hang on SIGINT
  kill -KILL $LIO $RVIZ 2>/dev/null
  pkill -f "lib/rviz2/rviz2 -d $HERE/fastlio_sim.rviz" 2>/dev/null   # the real binary, not just the `ros2 run` wrapper
}
trap cleanup EXIT

ros2 launch fast_lio mapping.launch.py use_sim_time:=true rviz:=false \
    config_path:="$HERE" config_file:=mid360_sim.yaml > "$HERE/results/live_fastlio.log" 2>&1 &
LIO=$!
ros2 run rviz2 rviz2 -d "$HERE/fastlio_sim.rviz" --ros-args -p use_sim_time:=true \
    > "$HERE/results/live_rviz.log" 2>&1 &
RVIZ=$!
sleep 6                                   # let RViz and FAST-LIO come up before data flows
ros2 bag play "$BAG" --clock -r 1.0 > "$HERE/results/live_play.log" 2>&1
echo "replay finished; RViz stays open - close it to quit"
wait $RVIZ
