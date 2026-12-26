"""Whole pick - carry - place without ROS, recorded localization errors replayed, with the true distances of both hands to everything beside the tote at Rack B (25 Hz).
cyc.py SIMDIR OUT WORKERS [K=V ...] -- idx ..."""
import sys,os,json,time
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
os.environ["MUJOCO_GL"]="egl"; A=sys.argv[1:]; K=A.index("--"); D,OUT,W=A[0],A[1],int(A[2]); KV=A[3:K]; IDX=[int(v) for v in A[K+1:]]; sys.path.insert(0,D); os.chdir(D)
PH=("place_raise","place_adv","place_low","lay_flat","release","open","retract")
def job(i):
    import numpy as np,mujoco,math,torch; torch.set_num_threads(1)
    from pathlib import Path
    import arms_mission as am
    for kv in KV: n,v=kv.split("=",1); assert hasattr(am,n),n; setattr(am,n,eval(v))
    rows=[]
    if not hasattr(am,"_C0"): am._C0=am.ContactMonitor
    wrap=lambda a:(a+180)%360-180; yaw=lambda R: math.degrees(math.atan2(R[1,0],R[0,0]))
    class Watch(am._C0):
        def __call__(s,env,phase):
            super().__call__(env,phase)
            if phase not in PH or env.tick%2: return
            m,d=env.m,env.d
            if not hasattr(s,"side_"):
                name=lambda g: mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) or ""
                bid=lambda n: mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,n)
                s.tot=[g for g in range(m.ngeom) if name(g).startswith("b_tote_1_")]; s.pos=[g for g in range(m.ngeom) if name(g).startswith("b_rack_post")]
                s.side_=[[g for g in range(m.ngeom) if m.geom_bodyid[g]==bid(f"{q}_wrist_roll_rubber_hand") and m.geom_type[g]==int(mujoco.mjtGeom.mjGEOM_MESH)] for q in ("left","right")]; s.rack=min(s.pos)
            out=[]
            for hands in s.side_:
                for things in (s.tot,s.pos): out.append(1000*min(mujoco.mj_geomDistance(m,d,h,g,0.4,None) for h in hands for g in things))
            Rr=d.geom_xmat[s.rack].reshape(3,3); b=yaw(Rr); Rt=d.xmat[env.tote_body].reshape(3,3); hold=env.grip>0 and getattr(env,"in_hands",None) is not None
            rows.append((env.t,PH.index(phase),*out,wrap(yaw(Rt)-b),wrap(math.degrees(env.pose[2])-b),wrap(yaw(env.held_tote()[1])-yaw(Rt)) if hold else 0.,*env.pose[:2],*d.xpos[env.tote_body]))
    am.ContactMonitor=Watch; am._w_domain=0
    rng=np.random.default_rng(42)
    for j in range(i+1): slot_a=int(rng.integers(1,3)); dy=float(rng.uniform(-0.03,0.03)); sh=(float(rng.uniform(-0.15,0.15)),float(rng.uniform(-0.15,0.15)),float(rng.uniform(-5,5)))
    R0=Path("/home/kt/humanoid/slam_ws/sim/results"); files=sorted(str(f) for f in (R0/"arms_ride_multiroom_trials").glob("*_loc_err.npy")); own=[str(f) for t in ("_multiroom","_edge","_new") for f in R0.glob(f"arms_lift2{t}_trials/trial_{i:02d}_loc_err.npy")]
    opts=dict(use_slam=False,use_nav2=False,localize=False,blocked=False,dynamic=False,loc_err=own[0] if own else files[i%len(files)])
    r=am.batch_trial((i,slot_a,dy,sh,"multiroom",opts,OUT+"_trials",None,float(np.random.default_rng(2000+i).uniform(0.5,0.9))))
    np.save(f"{OUT}_trials/c_{i}.npy",np.array(rows,np.float32)); return r
if __name__=="__main__":
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    os.makedirs(OUT+"_trials",exist_ok=True); t0=time.time(); rows=[]
    with ProcessPoolExecutor(W,mp_context=mp.get_context("spawn")) as ex:
        for n_,fu in enumerate(as_completed([ex.submit(job,i) for i in IDX]),1):
            r=fu.result(); rows.append(r); print(f"[{n_}/{len(IDX)}] {time.time()-t0:4.0f}s #{r['idx']} A{r['slot_a']} B{r.get('slot_b')} {'ok' if r['ok'] else 'FAIL'} {r['why'][:70]} hits {r['hits']} rack {r['rack_touch']} max_in {r.get('max_in_b')}",flush=True)
            json.dump(sorted(rows,key=lambda q:q["idx"]),open(OUT+".json","w"),default=float)
