"""whole_cycle_long_walk.py SIMDIR OUT WORKERS [K=V ...] -- idx...  whole pick - carry - place without ROS (recorded FAST-LIO2 errors replayed), the way to Rack B walked
WALK times (environment variable, 1 or 3, default 3), with a 10 Hz record of how the tote hangs in the hands.  Then: hang.py OUT"""
import sys,os,json,time,glob
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
os.environ["MUJOCO_GL"]="egl"; A=sys.argv[1:]; K=A.index("--"); D,OUT,W=A[0],A[1],int(A[2]); KV=A[3:K]; IDX=[int(v) for v in A[K+1:]]; sys.path.insert(0,D); os.chdir(D)
def job(i):
    import numpy as np,torch,math; torch.set_num_threads(1)
    import arms_mission as am
    for kv in KV: n,v=kv.split("=",1); assert hasattr(am,n),n; setattr(am,n,eval(v))
    rows=[]; names=[]
    W3=int(os.environ.get("WALK","3"))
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
            if env.grip<=0 or env.tick%5: return
            if phase not in names: names.append(phase)
            d=env.d; Rt=d.xmat[env.tote_body].reshape(3,3); Rh,ph=env.hands_frame(); g=Rt.T@(ph-d.xpos[env.tote_body]); Rb=d.xmat[env.pelvis].reshape(3,3); H=Rt.T@Rh
            hp=env.held_in_pelvis()
            rows.append((env.t,names.index(phase),math.degrees(math.asin(Rt[2,0])),1000*g[0],1000*g[2],math.degrees(math.asin(Rh[2,0])),math.degrees(math.asin(Rb[2,0])),*env.pose[:2],*hp))
    am.ContactMonitor=Watch; am._w_domain=0; rng=np.random.default_rng(42)
    for j in range(i+1): slot_a=int(rng.integers(1,3)); dy=float(rng.uniform(-0.03,0.03)); sh=(float(rng.uniform(-0.15,0.15)),float(rng.uniform(-0.15,0.15)),float(rng.uniform(-5,5)))
    B="/home/kt/humanoid/slam_ws/sim/results/low_shelf/"; fs=lambda q:[f for b in ("unseen","edge","new","multiroom") for f in glob.glob(f"{B}{b}_trials/{q}_loc_err.npy")]
    own=fs(f"trial_{i:02d}"); al=sorted(fs("*"))
    opts=dict(use_slam=False,use_nav2=False,localize=False,blocked=False,dynamic=False,loc_err=own[0] if own else al[i%len(al)])
    r=am.batch_trial((i,slot_a,dy,sh,"multiroom",opts,OUT+"_trials",None,float(np.random.default_rng(2000+i).uniform(0.5,0.9))))
    np.savez(f"{OUT}_trials/h_{i}.npz",a=np.array(rows,np.float32),n=np.array(names)); return r
if __name__=="__main__":
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    os.makedirs(OUT+"_trials",exist_ok=True); t0=time.time(); rows=[]
    with ProcessPoolExecutor(W,mp_context=mp.get_context("spawn")) as ex:
        for n_,fu in enumerate(as_completed([ex.submit(job,i) for i in IDX]),1):
            r=fu.result(); rows.append(r); print(f"[{n_}/{len(IDX)}] {time.time()-t0:4.0f}s #{r['idx']} {'ok' if r['ok'] else 'FAIL'} {r['why'][:70]} rack {r['rack_touch']} max_in {r.get('max_in_b')}",flush=True)
            json.dump(sorted(rows,key=lambda q:q["idx"]),open(OUT+".json","w"),default=float)
