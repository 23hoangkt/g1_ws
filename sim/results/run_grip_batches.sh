#!/bin/bash
# friction grip (no weld): the two-storey draw of arms_dynamic_guard (20 trials), then 8 multi-room trials; tote friction random 0.5-0.9
cd /home/kt/humanoid/slam_ws && source /opt/ros/humble/setup.bash && source install/setup.bash
export PYTHONPATH=$PWD/venv/lib/python3.10/site-packages:$PYTHONPATH MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd sim
md5sum arms_mission.py arm_pick.py arm_place.py arm_reach.py dock_env.py dynamic_avoid.py nav2_bridge.py gen_arms_model.py scene_arms_*.xml g1_23dof_slam.xml > results/arms_grip.md5
../venv/bin/python arms_mission.py --batch --n 20 --workers 6 --scene multistory --slam --localize --nav2 --dynamic --vary-actors --mu 0.5 0.9 --domain 90 --out results/arms_grip > results/arms_grip.log 2>&1
../venv/bin/python arms_mission.py --batch --n 8 --workers 6 --scene multiroom --slam --localize --nav2 --dynamic --vary-actors --mu 0.5 0.9 --domain 90 --out results/arms_grip_multiroom > results/arms_grip_multiroom.log 2>&1
