#!/bin/bash
# Set-down beside the upright at Rack B (slot 0 / 3): 20 multi-room scenarios beside an upright that nothing was ever run on, then 60 of the 78 trials of arms_lift2 (paired):
# all multi-room ones and 12 on two floors (the 6 beside an upright and 6 others; nothing on the way there has changed).  ~42 min
cd /home/kt/humanoid/slam_ws && source /opt/ros/humble/setup.bash && source install/setup.bash
export PYTHONPATH=$PWD/venv/lib/python3.10/site-packages:$PYTHONPATH MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd sim
md5sum arms_mission.py arm_pick.py arm_place.py arm_reach.py shelf_perception.py dock_env.py dock_domain.py dynamic_avoid.py nav2_bridge.py nav2_g1_params.yaml gen_arms_model.py test_set_down.py scene_arms_*.xml g1_23dof_slam.xml > results/arms_slot0.md5
COMMON="--batch --workers 6 --slam --localize --nav2 --dynamic --vary-actors --mu 0.5 0.9 --domain 90"
../venv/bin/python arms_mission.py $COMMON --scene multiroom --n 1400 --only 1267 1286 1289 1294 1297 1302 1304 1306 1315 1323 1326 1334 1346 1347 1351 1352 1354 1359 1372 1389 --out results/arms_slot0_unseen > results/arms_slot0_unseen.log 2>&1
../venv/bin/python arms_mission.py $COMMON --scene multiroom --n 156 --only 82 97 98 105 112 114 121 126 132 143 154 155 --out results/arms_slot0_edge > results/arms_slot0_edge.log 2>&1
../venv/bin/python arms_mission.py $COMMON --scene multiroom --n 80 --only $(seq 56 79) --out results/arms_slot0_multiroom > results/arms_slot0_multiroom.log 2>&1
../venv/bin/python arms_mission.py $COMMON --scene multistory --n 30 --only 0 1 2 3 4 5 6 7 15 17 26 29 --out results/arms_slot0 > results/arms_slot0.log 2>&1
../venv/bin/python arms_mission.py $COMMON --scene multiroom --n 95 --only $(seq 83 94) --out results/arms_slot0_new > results/arms_slot0_new.log 2>&1
