#!/bin/bash
# mover guard with the robot's real walking speeds: the 20 two-storey trials of arms_lunge again (paired) + 10 new ones (20-29), then 12 new multi-room trials (56-67)
cd /home/kt/humanoid/slam_ws && source /opt/ros/humble/setup.bash && source install/setup.bash
export PYTHONPATH=$PWD/venv/lib/python3.10/site-packages:$PYTHONPATH MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd sim
md5sum arms_mission.py arm_pick.py arm_place.py arm_reach.py dock_env.py dynamic_avoid.py nav2_bridge.py nav2_g1_params.yaml gen_arms_model.py scene_arms_*.xml g1_23dof_slam.xml > results/arms_guard2.md5
COMMON="--batch --workers 6 --slam --localize --nav2 --dynamic --vary-actors --mu 0.5 0.9 --domain 90"
../venv/bin/python arms_mission.py $COMMON --scene multistory --n 30 --out results/arms_guard2 > results/arms_guard2.log 2>&1
../venv/bin/python arms_mission.py $COMMON --scene multiroom --n 68 --only 56 57 58 59 60 61 62 63 64 65 66 67 --out results/arms_guard2_multiroom > results/arms_guard2_multiroom.log 2>&1
# standing blocks nobody mapped, no movers: the faster walk must still leave Nav2 time to go round
../venv/bin/python arms_mission.py --batch --workers 4 --slam --localize --nav2 --blocked --mu 0.5 0.9 --domain 90 --scene multistory --n 4 --out results/arms_guard2_blocked > results/arms_guard2_blocked.log 2>&1
