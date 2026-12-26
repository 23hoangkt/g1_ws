"""Whole pick - carry - place without ROS, recorded localization errors replayed: full.py SIMDIR OUT WORKERS [K=V] -- idx.  Logs the tote's slip in the hands and the body's depth at Rack B, 10 Hz."""
import sys, os, json, time
a=sys.argv[1:]; DEV,OUT,W=a[0],a[1],int(a[2]); k=a.index("--"); KV=a[3:k]; IDX=[int(v) for v in a[k+1:]]
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
os.environ["MUJOCO_GL"]="egl"; sys.path.insert(0,DEV)
import numpy as np
def job(i):
    import mujoco, arms_mission as am, math
    from pathlib import Path
    for kv in KV:
        n,v=kv.split("=",1); setattr(am,n,eval(v))
    if not hasattr(am,'_CM0'): am._CM0=am.ContactMonitor
    class Probe(am._CM0):
        def __init__(s,env): super().__init__(env); s.rows=[]; s.ph=[]; s.n=0; Probe.last=s
        def __call__(s,env,ph):
            super().__call__(env,ph)
            s.n+=1
            if ph not in s.ph: s.ph.append(ph)
            if s.n%5 or getattr(env,"in_hands",None) is None or env.grip<=0: return
            p,R=env.held_tote(); d=env.d; Rt=d.xmat[env.tote_body].reshape(3,3); v=Rt.T@(d.xpos[env.tote_body]-p); As=lambda q: math.degrees(math.asin(max(-1,min(1,q))))
            tf=env.tip_forces()
            s.rows.append((env.t,s.ph.index(ph),1000*v[0],1000*v[2],As(Rt[2,0])-As(R[2,0]),As(Rt[2,0]),As(Rt[2,1]),*d.xpos[env.pelvis],d.xpos[env.tote_body][2],min(tf[0][0],tf[1][0]),max(tf[0][1],tf[1][1]),env.lift_n if hasattr(env,"lift_n") else 0.))
    am.ContactMonitor=Probe; am._w_domain=0
    rng=np.random.default_rng(42)
    for j in range(i+1):
        slot_a=int(rng.integers(1,3)); dy=float(rng.uniform(-0.03,0.03)); sh=(float(rng.uniform(-0.15,0.15)),float(rng.uniform(-0.15,0.15)),float(rng.uniform(-5,5)))
    files=sorted(str(f) for f in Path("/home/kt/humanoid/slam_ws/sim/results/arms_ride_multiroom_trials").glob("*_loc_err.npy"))
    own=[str(f) for t in ('_multiroom','_edge','_new') for f in Path('/home/kt/humanoid/slam_ws/sim/results').glob(f'arms_lift2{t}_trials/trial_{i:02d}_loc_err.npy')]
    opts=dict(use_slam=False,use_nav2=False,localize=False,blocked=False,dynamic=False,loc_err=own[0] if own else files[i%len(files)])
    r=am.batch_trial((i,slot_a,dy,sh,"multiroom",opts,OUT+"_trials",None,float(np.random.default_rng(2000+i).uniform(0.5,0.9))))
    np.save(f"{OUT}_trials/f_{i}.npy",np.array(Probe.last.rows,np.float32)); r["phases"]=Probe.last.ph
    return r
if __name__=="__main__":
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    os.makedirs(OUT+"_trials",exist_ok=True); t0=time.time(); rows=[]
    with ProcessPoolExecutor(W,mp_context=mp.get_context("spawn")) as ex:
        for n_,fu in enumerate(as_completed([ex.submit(job,i) for i in IDX]),1):
            r=fu.result(); rows.append(r); print(f"[{n_}/{len(IDX)}] {time.time()-t0:4.0f}s #{r['idx']} A{r['slot_a']} B{r.get('slot_b')} {'ok' if r['ok'] else 'FAIL'} {r['why'][:70]} hits {r['hits']} rack {r['rack_touch']} max_in {r.get('max_in_b')}",flush=True)
            json.dump(sorted(rows,key=lambda q:q["idx"]),open(OUT+".json","w"))
