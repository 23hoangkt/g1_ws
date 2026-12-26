"""Per phase of one mission (no ROS, true pose): how many Rack tags the D435 reads, how many are inside the image, how high the tote / hands are."""
import os, sys, math, pickle
os.environ.setdefault("MUJOCO_GL","egl")
SIM=os.environ.get("SIMDIR","/home/kt/humanoid/slam_ws/sim"); sys.path.insert(0,SIM); os.chdir(SIM)
import numpy as np, mujoco, cv2
import arms_mission as A, apriltag_dock as AD
from apriltag_dock import MuJoCoAprilTagDetector
idx=int(sys.argv[1]); out=os.path.join(os.path.dirname(os.path.abspath(__file__)),sys.argv[2])
rng=np.random.default_rng(42)
for i in range(idx+1):
    sa=int(rng.integers(1,3)); dy=float(rng.uniform(-.03,.03)); sh=(float(rng.uniform(-.15,.15)),float(rng.uniform(-.15,.15)),float(rng.uniform(-5,5)))
env=A.make_env("multiroom"); m=env.m
det=[None]; rows=[]; last=[-1]; saved={}
tg={k:[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,n) for n in [f"{p}_tag_{s}" for s in range(4)]+[f"{p}_rtag_{s}" for s in range(8)]] for k,p in (("A","a"),("B","b"))}
sho=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,"left_shoulder_pitch_link")
adict=cv2.aruco.Dictionary_get(cv2.aruco.DICT_APRILTAG_36h11); par=cv2.aruco.DetectorParameters_create()
def cb(e,ph):
    d=e.d
    if e.t-last[0]<0.2: return
    last[0]=e.t
    if det[0] is None: det[0]=MuJoCoAprilTagDetector(m,d)
    D=det[0]; rgb,R,p=D._capture()
    c,ids=AD.find_tags(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY))
    ids=[] if ids is None else [int(x) for x in ids.flatten()]
    infr={}
    for k,gs in tg.items():
        n=0
        for g in gs:
            q=(d.geom_xpos[g]-p)@R
            if q[2]<0:
                u=D.K[0,0]*q[0]/-q[2]+D.K[0,2]; v=-D.K[1,1]*q[1]/-q[2]+D.K[1,2]
                n+= 0<u<848 and 0<v<480 and -q[2]<4 and (d.geom_xmat[g].reshape(3,3)[:,2]@(p-d.geom_xpos[g])>0)
        infr[k]=n
    tz=float(d.xpos[e.tote_body][2]); hz=float(max(d.geom_xpos[h.geom][2] for h in e.hands))
    rows.append((e.t,ph,sum(30<=i<38 or 10<=i<14 for i in ids),infr["A"],sum(20<=i<28 or 0<=i<4 for i in ids),infr["B"],tz,hz,float(d.xpos[sho][2]),float(p[2]),float(d.xpos[e.pelvis][2]),float(math.degrees(math.asin(-R[2,2])) if 0 else math.degrees(math.asin(R[2,2])))))
    im=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR); saved[ph]=im
log=A.run_mission(slot_a=sa,dy=dy,recess_a=0.0,seed=100+idx,verbose=True,env=env,shift_b=sh,scene="multiroom",on_tick=cb)
pickle.dump((rows,saved,{k:log.get(k) for k in("err_aim","tag_err_b","tag_err_b2","tag_n_b2","tag_err_a","tilt","set_down","slip","rel_flat")}|{"in_hands":env.in_hands}),open(out,"wb"))
print("phase          n   tagsA read/in frame  tagsB read/in  tote z   hand z  shoulder z  cam z  cam down")
seen=[]
for r in rows:
    if r[1] not in seen: seen.append(r[1])
for ph in seen:
    R=np.array([r[2:] for r in rows if r[1]==ph],float)
    a=R.mean(0); print(f"{ph:14s}{len(R):4d}   {a[0]:.1f}/{a[1]:.1f}   >=3:{(R[:,0]>=3).mean()*100:3.0f}%      {a[2]:.1f}/{a[3]:.1f}  >=3:{(R[:,2]>=3).mean()*100:3.0f}%   {a[4]:.2f}(max {R[:,4].max():.2f}) {a[5]:.2f}(max {R[:,5].max():.2f})  {a[6]:.2f}  {a[7]:.2f}  {a[9]:.0f}")
