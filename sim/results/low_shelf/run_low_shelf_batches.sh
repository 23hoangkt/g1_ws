#!/bin/bash
# The same 80 full missions as results/run_slot0_batches.sh (paired), with the shelf at 0.70 m and the tag strip at its back.  SIMDIR = code to run (default: the project).
cd /home/kt/humanoid/slam_ws && source /opt/ros/humble/setup.bash && source install/setup.bash
export PYTHONPATH=$PWD/venv/lib/python3.10/site-packages:$PYTHONPATH MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
O=$PWD/sim/results/low_shelf; PY=$PWD/venv/bin/python; cd ${SIMDIR:-$PWD/sim}
md5sum *.py scene_arms_*.xml g1_23dof_slam.xml nav2_g1_params.yaml > $O/code.md5
C="--batch --workers 6 --slam --localize --nav2 --dynamic --vary-actors --mu 0.5 0.9 --domain 90"
$PY -u arms_mission.py $C --scene multiroom --n 1400 --only 1267 1286 1289 1294 1297 1302 1304 1306 1315 1323 1326 1334 1346 1347 1351 1352 1354 1359 1372 1389 --out $O/unseen > $O/unseen.log 2>&1
$PY -u arms_mission.py $C --scene multistory --n 30 --only 0 1 2 3 4 5 6 7 15 17 26 29 --out $O/multistory > $O/multistory.log 2>&1
$PY -u arms_mission.py $C --scene multiroom --n 156 --only 82 97 98 105 112 114 121 126 132 143 154 155 --out $O/edge > $O/edge.log 2>&1
$PY -u arms_mission.py $C --scene multiroom --n 95 --only $(seq 83 94) --out $O/new > $O/new.log 2>&1
$PY -u arms_mission.py $C --scene multiroom --n 80 --only $(seq 56 79) --out $O/multiroom > $O/multiroom.log 2>&1
