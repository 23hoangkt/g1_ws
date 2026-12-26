"""How the hands sit on the tote (true), phase by phase, against its yaw at Rack B: twist.py SIMDIR WORKERS [K=V] -- idx ..."""
import sys,os,multiprocessing as mp
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
os.environ["MUJOCO_GL"]="egl"; A=sys.argv[1:]; K=A.index("--"); D,W=A[0],int(A[1]); KV=A[2:K]; sys.path.insert(0,D); os.chdir(D)
def run(i):
    import numpy as np,mujoco,math,torch,tempfile; torch.set_num_threads(1)
    from pathlib import Path
    import arms_mission as am
    for kv in KV: n,v=kv.split("=",1); setattr(am,n,eval(v))
    rows={}; tw=[None]
    if not hasattr(am,"_C0"): am._C0=am.ContactMonitor
    yaw=lambda R: math.degrees(math.atan2(R[1,0],R[0,0])); wrap=lambda a:(a+180)%360-180
    class Watch(am._C0):
        def __call__(s,env,phase):
            super().__call__(env,phase)
            if env.grip<=0 or getattr(env,"in_hands",None) is None: return
            tw[0]=math.degrees(env.in_twist); d=env.d; Rt=d.xmat[env.tote_body].reshape(3,3); Rb=d.xmat[env.pelvis].reshape(3,3); T=Rt.T; h=[x.plate(d) for x in env.hands]
            pit=[math.degrees(math.atan2((T@x[2])[2],(T@x[2])[0])) for x in h]; c=[1000*(T@(x[0]-d.xpos[env.tote_body])) for x in h]; rt=Rb.T@Rt
            rows.setdefault(phase,[]).append((*pit,c[0][0],c[1][0],c[0][2],c[1][2],yaw(rt),math.degrees(math.asin(rt[2,1]))))
    am.ContactMonitor=Watch; am._w_domain=0
    rng=np.random.default_rng(42)
    for j in range(i+1): slot_a=int(rng.integers(1,3)); dy=float(rng.uniform(-0.03,0.03)); sh=(float(rng.uniform(-0.15,0.15)),float(rng.uniform(-0.15,0.15)),float(rng.uniform(-5,5)))
    files=sorted(str(f) for f in Path("/home/kt/humanoid/slam_ws/sim/results/arms_ride_multiroom_trials").glob("*_loc_err.npy"))
    opts=dict(use_slam=False,use_nav2=False,localize=False,blocked=False,dynamic=False,loc_err=files[i%len(files)])
    r=am.batch_trial((i,slot_a,dy,sh,"multiroom",opts,tempfile.mkdtemp(),None,float(np.random.default_rng(2000+i).uniform(0.5,0.9))))
    f=lambda ph:np.mean(rows[ph][-60:],axis=0) if ph in rows else np.full(8,np.nan)
    return i,tw[0],{p:f(p) for p in ("lift","carry_pose","travel","place_raise","place_adv","place_low")}
if __name__=="__main__":
    import numpy as np
    with mp.get_context("spawn").Pool(W) as p: R=p.map(run,[int(v) for v in A[K+1:]],chunksize=1)
    for ph in ("lift","travel","place_raise","place_adv"):
        print(f"{ph}: hands' pitch against the tote left, right, difference [deg] | their x left right, z left right in the tote's frame [mm] | tote against the body yaw roll [deg]")
        for i,t,o in R: v=o[ph]; print("  #%d noted twist %+5.1f | %+5.1f %+5.1f  %+5.1f | %+4.0f %+4.0f  %+4.0f %+4.0f | %+5.1f %+5.1f"%(i,t,v[0],v[1],v[0]-v[1],*v[2:6],v[6],v[7]))
    t=np.array([r[1] for r in R]); Y=np.array([r[2]["place_adv"][6] for r in R]); dz=np.array([r[2]["place_adv"][4]-r[2]["place_adv"][5] for r in R]); dp=np.array([r[2]["place_adv"][0]-r[2]["place_adv"][1] for r in R]); dx=np.array([r[2]["place_adv"][2]-r[2]["place_adv"][3] for r in R])
    print("r of the tote's yaw in the walk-in with: noted twist %.2f, pitch difference %.2f, height difference %.2f, x difference %.2f"%tuple(np.corrcoef(Y,v)[0,1] for v in (t,dp,dz,dx)))
