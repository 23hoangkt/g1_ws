#!/bin/bash
# set-down with the tote riding with the body: the 30 two-storey trials of arms_guard2 again (paired), then its 12 multi-room trials again (56-67) + 12 new ones (68-79)
cd /home/kt/humanoid/slam_ws && source /opt/ros/humble/setup.bash && source install/setup.bash
export PYTHONPATH=$PWD/venv/lib/python3.10/site-packages:$PYTHONPATH MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd sim
md5sum arms_mission.py arm_pick.py arm_place.py arm_reach.py dock_env.py dynamic_avoid.py nav2_bridge.py nav2_g1_params.yaml gen_arms_model.py scene_arms_*.xml g1_23dof_slam.xml > results/arms_ride.md5
COMMON="--batch --workers 6 --slam --localize --nav2 --dynamic --vary-actors --mu 0.5 0.9 --domain 90"
../venv/bin/python arms_mission.py $COMMON --scene multiroom --n 80 --only $(seq 56 79) --out results/arms_ride_multiroom > results/arms_ride_multiroom.log 2>&1
../venv/bin/python arms_mission.py $COMMON --scene multistory --n 30 --out results/arms_ride > results/arms_ride.log 2>&1
