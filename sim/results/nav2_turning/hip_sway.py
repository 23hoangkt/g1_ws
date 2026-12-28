"""The turn rate and heading sway of the hips while the robot steps on the spot with the tote -> sway.npz (for odometry_variants.py)"""
import sys,math,numpy as np; sys.path.insert(0,'/home/kt/humanoid/slam_ws/sim'); import os; OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'sway.npz'); os.chdir('/home/kt/humanoid/slam_ws/sim')
from arm_pick import PickEnv
import arms_mission as am
env=PickEnv(); env.reset(-3.,0.,0.,tote_kg=3.0); env.set_mu(.7); env.d.mocap_pos[env.support_mocap]=(5,5,-1); W=[];Y=[]
for k in range(1400):
    env.step((am.CARRY_BIAS[0],0.,0.)); 
    if k>=200: W.append(env.body_velocity[2]); Y.append(env.pose[2])
W=np.array(W); Y=np.unwrap(Y); t=np.arange(len(Y))*.02; r=Y-np.convolve(np.pad(Y,20,mode='edge'),np.ones(41)/41,'valid')
np.savez(OUT,w=W-W.mean(),yaw=r); f=np.abs(np.fft.rfft(W-W.mean())); fr=np.fft.rfftfreq(len(W),.02)
print('turn rate on the spot: sd %.2f max %.2f rad/s, mean %.3f; heading sway sd %.1f deg; main frequencies Hz'%(W.std(),abs(W).max(),W.mean(),np.degrees(r.std())),fr[np.argsort(-f)[:5]])
