"""Rack A: true clearance of hands / elbows / picked tote to the neighbouring totes during the pick.  pick.py DEVDIR OUT WORKERS [K=V] -- idx"""
import sys, os, json, time
a=sys.argv[1:]; DEV,OUT,W=a[0],a[1],int(a[2]); k=a.index("--"); KV=a[3:k]; IDX=[int(v) for v in a[k+1:]]
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
os.environ["MUJOCO_GL"]="egl"; sys.path.insert(0,DEV)
import numpy as np
PH=("pick_raise","pick_adv","pick_ins","pick_cls","touch","grasp","lift","back_out")
def job(i):
    import mujoco, arms_mission as am, math
    from pathlib import Path
    for kv in KV:
        n,v=kv.split("=",1); setattr(am,n,eval(v))
    if not hasattr(am,'_CM0'): am._CM0=am.ContactMonitor
    slot_box={}
    class Probe(am._CM0):
        def __init__(s,env):
            super().__init__(env); s.rows=[]; Probe.last=s; m=env.m
            s.g=lambda n: mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,n)
            col=lambda bn:[q for q in range(m.ngeom) if m.geom_bodyid[q]==mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,bn) and m.geom_contype[q]][0]
            s.H=[col("left_wrist_roll_rubber_hand"),col("right_wrist_roll_rubber_hand")]; s.E=[col("left_elbow_link"),col("right_elbow_link")]
            s.nb=[s.g(f"tote_1_{slot_box['a']+1}"),s.g(f"tote_1_{slot_box['a']-1}")]
        def __call__(s,env,ph):
            super().__call__(env,ph)
            if ph not in PH: return
            m,d=env.m,env.d; f=np.zeros(6)
            D=lambda a_,b_: mujoco.mj_geomDistance(m,d,a_,b_,0.3,f) if m.geom_group[b_]==0 else 0.3
            p=d.xpos[env.pelvis]; Rp=d.xmat[env.pelvis].reshape(3,3); t=d.xpos[env.tote_body]; Rt=d.xmat[env.tote_body].reshape(3,3)
            tips=[h.plate(d)[0] for h in env.hands]
            s.rows.append((env.t,PH.index(ph),D(s.H[0],s.nb[0]),D(s.H[1],s.nb[1]),D(s.E[0],s.nb[0]),D(s.E[1],s.nb[1]),D(env.tote_geom,s.nb[0]),D(env.tote_geom,s.nb[1]),
              p[0],p[1],math.atan2(Rp[1,0],Rp[0,0]),t[0],t[1],t[2],math.atan2(Rt[1,0],Rt[0,0]),math.asin(Rt[2,1]),tips[0][1],tips[1][1],tips[0][0]))
    am.ContactMonitor=Probe; am._w_domain=0
    if hasattr(am,"log_dir_cen"): am.log_dir_cen=f"{OUT}_trials/c_{i}.npy"
    rng=np.random.default_rng(42)
    for j in range(i+1):
        slot_a=int(rng.integers(1,3)); dy=float(rng.uniform(-0.03,0.03)); sh=(float(rng.uniform(-0.15,0.15)),float(rng.uniform(-0.15,0.15)),float(rng.uniform(-5,5)))
    slot_box['a']=slot_a
    files=sorted(str(f) for f in Path("/home/kt/humanoid/slam_ws/sim/results/arms_ride_multiroom_trials").glob("*_loc_err.npy"))
    opts=dict(use_slam=False,use_nav2=False,localize=False,blocked=False,dynamic=False,loc_err=files[i%len(files)],stop_before="turn_a")
    r=am.batch_trial((i,slot_a,dy,sh,"multiroom",opts,OUT+"_trials",None,float(np.random.default_rng(2000+i).uniform(0.5,0.9))))
    np.save(f"{OUT}_trials/p_{i}.npy",np.array(Probe.last.rows,np.float32)); r["y_aim"]=[-0.9,-0.3,0.3,0.9][slot_a]+dy
    return r
if __name__=="__main__":
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    os.makedirs(OUT+"_trials",exist_ok=True); t0=time.time(); rows=[]
    with ProcessPoolExecutor(W,mp_context=mp.get_context("spawn")) as ex:
        for n_,fu in enumerate(as_completed([ex.submit(job,i) for i in IDX]),1):
            r=fu.result(); rows.append(r); print(f"[{n_}/{len(IDX)}] {time.time()-t0:4.0f}s #{r['idx']} A{r['slot_a']} {r['why'][:60]} hits {r['hits']} rack {r['rack_touch']}",flush=True)
            json.dump(sorted(rows,key=lambda q:q["idx"]),open(OUT+".json","w"))
