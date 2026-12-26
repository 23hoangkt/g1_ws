"""Seen from above at the moment the left hand is closest to what stands beside it while the tote is lowered: shot.py SIMDIR OUT.png IDX   (whole cycle, recorded localization errors replayed)"""
import sys,os,json,math
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
os.environ["MUJOCO_GL"]="egl"; D,OUT,i=sys.argv[1],sys.argv[2],int(sys.argv[3]); sys.path.insert(0,D); os.chdir(D)
import numpy as np,mujoco,torch,tempfile; torch.set_num_threads(1)
from pathlib import Path
import arms_mission as am
C0=am.ContactMonitor; best=dict(d=1e9)
class Watch(C0):
    def __call__(s,env,phase):
        super().__call__(env,phase)
        if phase!="place_low": return
        m,d=env.m,env.d
        if not hasattr(s,"hand_"):
            name=lambda g: mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) or ""
            b=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,"left_wrist_roll_rubber_hand")
            s.hand_=[g for g in range(m.ngeom) if m.geom_bodyid[g]==b and m.geom_type[g]==int(mujoco.mjtGeom.mjGEOM_MESH)]
            s.near_=[g for g in range(m.ngeom) if name(g).startswith("b_tote_1_") or name(g).startswith("b_rack_post")]
            s.ren_=mujoco.Renderer(m,480,640)
            s.high_=[g for g in range(m.ngeom) if name(g).startswith("b_")]
        gap=1000*min(mujoco.mj_geomDistance(m,d,h,g,0.4,None) for h in s.hand_ for g in s.near_)
        if gap<best["d"]:
            R=d.xmat[env.tote_body].reshape(3,3); p=d.xpos[env.tote_body].copy(); best.update(d=gap,yaw=math.degrees(math.atan2(R[1,0],R[0,0])),t=env.t)
            keep=m.geom_rgba.copy()
            for g in s.high_:
                if d.geom_xpos[g][2]>1.2: m.geom_rgba[g,3]=0.0
            cam=mujoco.MjvCamera(); cam.type=mujoco.mjtCamera.mjCAMERA_FREE; cam.lookat[:]=(p[0]-0.12,p[1]+0.05,p[2]); cam.distance=1.55; cam.elevation=-89.0; cam.azimuth=0.0
            s.ren_.update_scene(d,cam); best["img"]=s.ren_.render().copy(); m.geom_rgba[:]=keep
am.ContactMonitor=Watch; am._w_domain=0
rng=np.random.default_rng(42)
for j in range(i+1): slot_a=int(rng.integers(1,3)); dy=float(rng.uniform(-0.03,0.03)); sh=(float(rng.uniform(-0.15,0.15)),float(rng.uniform(-0.15,0.15)),float(rng.uniform(-5,5)))
R0=Path("/home/kt/humanoid/slam_ws/sim/results"); files=sorted(str(f) for f in (R0/"arms_ride_multiroom_trials").glob("*_loc_err.npy"))
opts=dict(use_slam=False,use_nav2=False,localize=False,blocked=False,dynamic=False,loc_err=files[i%len(files)])
r=am.batch_trial((i,slot_a,dy,sh,"multiroom",opts,tempfile.mkdtemp(),None,float(np.random.default_rng(2000+i).uniform(0.5,0.9))))
from PIL import Image
Image.fromarray(best["img"]).save(OUT); print(json.dumps(dict(idx=i,gap=round(best["d"],1),yaw=round(best["yaw"]-sh[2],1),ok=r["ok"],hits=[(h[0],h[1],h[2],round(h[-1],1)) for h in r["hits"]],slot=r.get("slot_b"))))
