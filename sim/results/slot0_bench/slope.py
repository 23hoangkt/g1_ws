"""How far the tote is turned in the set-down for how much the noted twist was wrong: slope.py SIMDIR WORKERS -- idx ..."""
import sys,os,multiprocessing as mp
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
os.environ["MUJOCO_GL"]="egl"; A=sys.argv[1:]; K=A.index("--"); D,W=A[0],int(A[1]); sys.path.insert(0,D); os.chdir(D)
def run(i):
    import numpy as np,mujoco,math,torch,tempfile; torch.set_num_threads(1)
    from pathlib import Path
    import arms_mission as am
    o=dict(noted=np.nan,real=[],yaw=[],late=np.nan)
    if not hasattr(am,"_C0"): am._C0=am.ContactMonitor
    yaw=lambda R: math.degrees(math.atan2(R[1,0],R[0,0]))
    class Watch(am._C0):
        def __call__(s,env,phase):
            super().__call__(env,phase); d=env.d
            if env.grip<=0 or getattr(env,"in_hands",None) is None: return
            (_,nl,ll),(_,nr,lr)=(h.plate(d) for h in env.hands); Rh=env.hands_frame()[0]; tw=math.degrees(math.atan2(np.cross(lr,ll)@Rh[:,1],ll@lr))
            if np.isnan(o["noted"]): o["noted"]=math.degrees(env.in_twist)
            if phase=="place_raise": o["real"].append(tw)
            if phase=="place_low": o["yaw"].append(yaw(d.xmat[env.tote_body].reshape(3,3))); o["late"]=math.degrees(env.in_twist)
    am.ContactMonitor=Watch; am._w_domain=0
    rng=np.random.default_rng(42)
    for j in range(i+1): slot_a=int(rng.integers(1,3)); dy=float(rng.uniform(-0.03,0.03)); sh=(float(rng.uniform(-0.15,0.15)),float(rng.uniform(-0.15,0.15)),float(rng.uniform(-5,5)))
    files=sorted(str(f) for f in Path("/home/kt/humanoid/slam_ws/sim/results/arms_ride_multiroom_trials").glob("*_loc_err.npy"))
    opts=dict(use_slam=False,use_nav2=False,localize=False,blocked=False,dynamic=False,loc_err=files[i%len(files)])
    r=am.batch_trial((i,slot_a,dy,sh,"multiroom",opts,tempfile.mkdtemp(),None,float(np.random.default_rng(2000+i).uniform(0.5,0.9))))
    return i,o["noted"],float(np.mean(o["real"][-40:])) if o["real"] else np.nan,o["late"],float(np.median(o["yaw"]))-sh[2] if o["yaw"] else np.nan
if __name__=="__main__":
    import numpy as np
    with mp.get_context("spawn").Pool(W) as p: R=p.map(run,[int(v) for v in A[K+1:]],chunksize=1)
    for r in R: print("#%d twist noted at Rack A %+5.1f, really at Rack B %+5.1f, used while lowering %+5.1f, tote turned %+5.1f deg"%r)
    a=np.array([r[1:] for r in R]); a=a[~np.isnan(a).any(1)]; e=a[:,2]-a[:,1]
    print(len(a),"noted %+.1f±%.1f (%.1f..%.1f), real %+.1f±%.1f (%.1f..%.1f)"%(a[:,0].mean(),a[:,0].std(),a[:,0].min(),a[:,0].max(),a[:,1].mean(),a[:,1].std(),a[:,1].min(),a[:,1].max()))
    if e.std()>0.5: print("yaw = %.2f x (used - real) %+.2f, r = %.2f"%(*np.polyfit(e,a[:,3],1),np.corrcoef(e,a[:,3])[0,1]))
