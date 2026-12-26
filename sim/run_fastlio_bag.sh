#!/usr/bin/env bash
# Usage: run_fastlio_bag.sh <bag_dir> <out_prefix> [config_yaml]
# Replays a recorded bag into FAST-LIO (sim time), logs /Odometry as <out>_est.tum and
# saves the map to <out>_map.pcd through FAST-LIO's /map_save service.
# (no `set -u`: ROS's setup.bash is not nounset-safe)
BAG=$(realpath "$1"); OUT=$(realpath -m "$2"); CFG=${3:-$(dirname "$0")/mid360_sim.yaml}
CFG=$(realpath "$CFG")
WS=/home/kt/humanoid/slam_ws
source /opt/ros/humble/setup.bash; source $WS/install/setup.bash
export PYTHONPATH=$WS/venv/lib/python3.10/site-packages:$PYTHONPATH
mkdir -p "$(dirname "$OUT")"
rm -f "$OUT"_est.tum "$OUT"_map.pcd

# per-run copy of the config with an absolute map path (indentation preserved)
CFGDIR="$OUT"_cfg; mkdir -p "$CFGDIR"
sed -E "s|^( *)map_file_path:.*|\1map_file_path: \"${OUT}_map.pcd\"|" "$CFG" > "$CFGDIR/$(basename "$CFG")"

ros2 launch fast_lio mapping.launch.py use_sim_time:=true rviz:=false \
    config_path:="$CFGDIR" config_file:=$(basename "$CFG") > "$OUT"_fastlio.log 2>&1 &
LIO=$!
$WS/venv/bin/python $(dirname "$0")/tum_logger.py "$OUT"_est.tum > "$OUT"_logger.log 2>&1 &
LOG=$!
sleep 4
ros2 bag play "$BAG" --clock -r 1.0 > "$OUT"_play.log 2>&1
sleep 3
ros2 service call /map_save std_srvs/srv/Trigger "{}" > "$OUT"_mapsave.log 2>&1
sleep 2
kill -INT $LOG 2>/dev/null; sleep 2
kill -INT $LIO 2>/dev/null; sleep 4
# FAST_LIO can hang on shutdown (its SIGINT handler calls rclcpp::shutdown); leave nothing behind
pkill -KILL -f "install/fast_lio/lib/fast_lio/fastlio_mapping" 2>/dev/null
kill -KILL $LIO 2>/dev/null
echo "finished; est: ${OUT}_est.tum ($(wc -l < "$OUT"_est.tum) poses)  map: $(ls -la "${OUT}_map.pcd" 2>/dev/null | awk '{print $5" bytes"}')"
