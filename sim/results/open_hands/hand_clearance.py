"""hand_clearance.py SIMDIR OUT WORKERS [K=V ...] -- idx...   whole pick - carry - place without ROS (recorded FAST-LIO2 errors replayed), the way to Rack B walked WALK times (default 3).
Records at 50 Hz, from the moment the board has the tote until the hands are out, the true distance of each hand to what stands beside the tote, to the tote itself, and where the hands and the body are."""
import sys,os,json,time,glob
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
os.environ["MUJOCO_GL"]="egl"; A=sys.argv[1:]; K=A.index("--"); D,OUT,W=A[0],A[1],int(A[2]); KV=A[3:K]; IDX=[int(v) for v in A[K+1:]]; sys.path.insert(0,D); os.chdir(D)
PH=("lay_flat","release","open","retract")
def job(i):
    import numpy as np,torch,math,mujoco; torch.set_num_threads(1)
    import arms_mission as am
    for kv in KV: n,v=kv.split("=",1); assert hasattr(am,n),n; setattr(am,n,eval(v))
    rows=[]; W3=int(os.environ.get("WALK","3"))
    if W3>1 and not hasattr(am,"_PF"):
        am._PF=am.PathFollower; pl=am.path_length
        def again(path,*a,**k):
            p=[tuple(q) for q in path]
            return am._PF(p+(p[-2::-1]+p[1:])*((W3-1)//2),*a,**k)
        am.PathFollower=again; am.path_length=lambda p: W3*pl(p)
    if not hasattr(am,"_C0"): am._C0=am.ContactMonitor
    class Watch(am._C0):
        def __call__(s,env,phase):
            super().__call__(env,phase)
            if phase not in PH: return
            m,d=env.m,env.d
            if not hasattr(s,"H"):
                name=lambda g: mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) or ""; bid=lambda n: mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,n)
                s.T=[g for g in range(m.ngeom) if name(g).startswith("b_tote_1_")]; s.P=[g for g in range(m.ngeom) if name(g).startswith("b_rack_post")]
                s.H=[[g for g in range(m.ngeom) if m.geom_bodyid[g]==bid(f"{q}_wrist_roll_rubber_hand") and m.geom_type[g]==int(mujoco.mjtGeom.mjGEOM_MESH)] for q in ("left","right")]
                s.own=[g for g in range(m.ngeom) if m.geom_bodyid[g]==env.tote_body and int(m.geom_type[g])==int(mujoco.mjtGeom.mjGEOM_BOX)]; s.b=[bid(f"{q}_wrist_roll_rubber_hand") for q in ("left","right")]
            Rr=d.geom_xmat[min(s.P)].reshape(3,3); o=np.mean([d.geom_xpos[g] for g in s.P if abs(d.geom_xpos[g][2]-d.geom_xpos[min(s.P)][2])<.01],axis=0); loc=lambda p: Rr.T@(np.asarray(p)-o)
            near=lambda hs,gs: min(mujoco.mj_geomDistance(m,d,h,g,0.4,None) for h in hs for g in gs)
            row=[env.t,PH.index(phase)]
            for q,h in enumerate(s.H):
                R=Rr.T@d.xmat[s.b[q]].reshape(3,3); side=1. if q==0 else -1.
                pad=loc(d.geom_xpos[env.hands[q].geom]); nn=Rr.T@env.hands[q].plate(d)[1]
                row+=[near(h,s.T),near(h,s.P),near(h,s.own),*pad,*nn]
            bp=loc([*env.pose[:2],0]); yb=math.atan2(Rr[1,0],Rr[0,0])
            row+=[bp[0],bp[1],(env.pose[2]-yb+math.pi)%(2*math.pi)-math.pi,*loc(d.xpos[env.tote_body])]
            rows.append(row)
    am.ContactMonitor=Watch; am._w_domain=0; rng=np.random.default_rng(42)
    for j in range(i+1): slot_a=int(rng.integers(1,3)); dy=float(rng.uniform(-0.03,0.03)); sh=(float(rng.uniform(-0.15,0.15)),float(rng.uniform(-0.15,0.15)),float(rng.uniform(-5,5)))
    B=os.environ.get("ERR","/home/kt/humanoid/slam_ws/sim/results/nav2_turning/"); fs=lambda q:[f for b in ("unseen","edge","new","multiroom") for f in glob.glob(f"{B}{b}_trials/{q}_loc_err.npy")]
    own=fs(f"trial_{i:02d}"); al=sorted(fs("*"))
    opts=dict(use_slam=False,use_nav2=False,localize=False,blocked=False,dynamic=False,loc_err=own[0] if own else al[i%len(al)])
    r=am.batch_trial((i,slot_a,dy,sh,"multiroom",opts,OUT+"_trials",None,float(np.random.default_rng(2000+i).uniform(0.5,0.9))))
    np.save(f"{OUT}_trials/k_{i}.npy",np.array(rows,np.float32)); return r
if __name__=="__main__":
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    os.makedirs(OUT+"_trials",exist_ok=True); t0=time.time(); rows=[]
    with ProcessPoolExecutor(W,mp_context=mp.get_context("spawn")) as ex:
        for n_,fu in enumerate(as_completed([ex.submit(job,i) for i in IDX]),1):
            r=fu.result(); rows.append(r); print(f"[{n_}/{len(IDX)}] {time.time()-t0:4.0f}s #{r['idx']} slot {r.get('slot_b')} {'ok' if r['ok'] else 'FAIL'} {r['why'][:70]} rack {r['rack_touch']} max_in {r.get('max_in_b')}",flush=True)
            json.dump(sorted(rows,key=lambda q:q["idx"]),open(OUT+".json","w"),default=float)
