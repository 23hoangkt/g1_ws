"""When does the tote turn against the hands, and against the body?  yawhist.py SIMDIR WORKERS -- idx...   Whole cycle, per phase: believed minus true yaw, true yaw against the body, hands' normals, at the end of each phase."""
import sys,os,multiprocessing as mp
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
os.environ["MUJOCO_GL"]="egl"; A=sys.argv[1:]; K=A.index("--"); D,W=A[0],int(A[1]); KV=A[2:K]; sys.path.insert(0,D); os.chdir(D)
def run(i):
    import numpy as np,mujoco,math,torch,tempfile; torch.set_num_threads(1)
    from pathlib import Path
    import arms_mission as am
    for kv in KV: n,v=kv.split("=",1); setattr(am,n,eval(v))
    rows=[]
    if not hasattr(am,"_C0"): am._C0=am.ContactMonitor
    yaw=lambda R: math.degrees(math.atan2(R[1,0],R[0,0])); wrap=lambda a:(a+180)%360-180
    class Watch(am._C0):
        def __call__(s,env,phase):
            super().__call__(env,phase)
            if env.grip<=0 or getattr(env,"in_hands",None) is None: return
            d=env.d; Rt=d.xmat[env.tote_body].reshape(3,3); p,R=env.held_tote(); b=math.degrees(env.pose[2]); nn=[h.plate(d)[1] for h in env.hands]; hl,hr=nn       # inward normals: left points to -y, right to +y
            yl=math.degrees(math.atan2(hl[0],-hl[1])); yr=math.degrees(math.atan2(-hr[0],hr[1])); cl,cr=[h.plate(d)[0] for h in env.hands]; v=cl-cr; lin=math.degrees(math.atan2(-v[0],v[1]))
            rows.append((phase,wrap(yaw(R)-yaw(Rt)),wrap(yaw(Rt)-b),wrap(yl-b),wrap(yr-b),wrap(lin-b),env.grip))
    am.ContactMonitor=Watch; am._w_domain=0
    rng=np.random.default_rng(42)
    for j in range(i+1): slot_a=int(rng.integers(1,3)); dy=float(rng.uniform(-0.03,0.03)); sh=(float(rng.uniform(-0.15,0.15)),float(rng.uniform(-0.15,0.15)),float(rng.uniform(-5,5)))
    files=sorted(str(f) for f in Path("/home/kt/humanoid/slam_ws/sim/results/arms_ride_multiroom_trials").glob("*_loc_err.npy")); own=[str(f) for t in ('_multiroom','_edge','_new') for f in Path('/home/kt/humanoid/slam_ws/sim/results').glob(f'arms_lift2{t}_trials/trial_{i:02d}_loc_err.npy')]
    opts=dict(use_slam=False,use_nav2=False,localize=False,blocked=False,dynamic=False,loc_err=own[0] if own else files[i%len(files)])
    r=am.batch_trial((i,slot_a,dy,sh,"multiroom",opts,tempfile.mkdtemp(),None,float(np.random.default_rng(2000+i).uniform(0.5,0.9))))
    out=[]; ph=[]
    for q in rows:
        if q[0] not in ph: ph.append(q[0])
    for p in ph:
        v=np.array([q[1:] for q in rows if q[0]==p]); out.append((p,*np.mean(v[-40:],axis=0)))
    if not rows: return i,False,r["why"],[]
    first=rows[0]
    return i,r["ok"],first,out
if __name__=="__main__":
    import numpy as np
    with mp.get_context("spawn").Pool(W) as p: R=p.map(run,[int(v) for v in A[K+1:]],chunksize=1)
    ph=[]
    for _,_,_,o in R:
        for q in o:
            if q[0] not in ph: ph.append(q[0])
    print("mean of the last 0.8 s of each phase, all runs [deg]:  phase | believed minus true yaw | true tote yaw against the body | left hand's face, right hand's face, line between the hands, all against the body | squeeze")
    f=np.array([q[2][1:] for q in R],float); print("  first moment of the squeeze".ljust(22),"%+5.1f±%.1f | %+5.1f±%.1f | %+5.1f %+5.1f %+5.1f | %.0f"%(f[:,0].mean(),f[:,0].std(),f[:,1].mean(),f[:,1].std(),f[:,2].mean(),f[:,3].mean(),f[:,4].mean(),f[:,5].mean()))
    for p in ph:
        v=np.array([q[1:] for r in R for q in r[3] if q[0]==p],float); print(" ",p.ljust(20),"%+5.1f±%.1f | %+5.1f±%.1f | %+5.1f %+5.1f %+5.1f | %.0f"%(v[:,0].mean(),v[:,0].std(),v[:,1].mean(),v[:,1].std(),v[:,2].mean(),v[:,3].mean(),v[:,4].mean(),v[:,5].mean()))
