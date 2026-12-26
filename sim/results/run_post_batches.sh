#!/bin/bash
# hands clear of the uprights: 12 NEW multi-room trials whose free slot is next to an upright, then the 24 multi-room and 30 two-storey trials of arms_ride again (paired)
cd /home/kt/humanoid/slam_ws && source /opt/ros/humble/setup.bash && source install/setup.bash
export PYTHONPATH=$PWD/venv/lib/python3.10/site-packages:$PYTHONPATH MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd sim
md5sum arms_mission.py arm_pick.py arm_place.py arm_reach.py shelf_perception.py dock_env.py dynamic_avoid.py nav2_bridge.py nav2_g1_params.yaml gen_arms_model.py scene_arms_*.xml g1_23dof_slam.xml > results/arms_post.md5
COMMON="--batch --workers 6 --slam --localize --nav2 --dynamic --vary-actors --mu 0.5 0.9 --domain 90"
../venv/bin/python arms_mission.py $COMMON --scene multiroom --n 156 --only 82 97 98 105 112 114 121 126 132 143 154 155 --out results/arms_post_edge > results/arms_post_edge.log 2>&1
../venv/bin/python arms_mission.py $COMMON --scene multiroom --n 80 --only $(seq 56 79) --out results/arms_post_multiroom > results/arms_post_multiroom.log 2>&1
../venv/bin/python arms_mission.py $COMMON --scene multistory --n 30 --out results/arms_post > results/arms_post.log 2>&1
