#!/bin/bash
# set-down without the lunge: the 20 two-storey and 8 multi-room trials of arms_grip again (paired), then 12 multi-room trials nobody has looked at (44-55); friction 0.5-0.9
cd /home/kt/humanoid/slam_ws && source /opt/ros/humble/setup.bash && source install/setup.bash
export PYTHONPATH=$PWD/venv/lib/python3.10/site-packages:$PYTHONPATH MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd sim
md5sum arms_mission.py arm_pick.py arm_place.py arm_reach.py dock_env.py dynamic_avoid.py nav2_bridge.py gen_arms_model.py scene_arms_*.xml g1_23dof_slam.xml > results/arms_lunge.md5
COMMON="--batch --workers 6 --slam --localize --nav2 --dynamic --vary-actors --mu 0.5 0.9 --domain 90"
../venv/bin/python arms_mission.py $COMMON --scene multiroom --n 56 --only 0 1 2 3 4 5 6 7 44 45 46 47 48 49 50 51 52 53 54 55 --out results/arms_lunge_multiroom > results/arms_lunge_multiroom.log 2>&1
../venv/bin/python arms_mission.py $COMMON --scene multistory --n 20 --out results/arms_lunge > results/arms_lunge.log 2>&1
