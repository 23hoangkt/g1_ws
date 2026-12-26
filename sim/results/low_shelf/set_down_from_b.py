"""Set-down only: starts at Rack B with the tote in the hands, no ROS, several trials in parallel (~25 trials/min on 12 cores).
  LOCERR=results/arms_slot0_unseen_trials V=1 NP=10 [LO=first] set_down_from_b.py N [NAME=VALUE ...]      trials LO..N-1; NAME = a module constant of arms_mission, e.g. SINK=0.05
LOCERR replays localization errors recorded by a FAST-LIO2 batch (absolute path); SIMDIR = another copy of the code.  Prints per trial (V=1) how far the body steps back between touch and
release, how far it comes in again after it, how far it sways and turns, and what was touched; then one line of means and maxima."""
import os,sys,math,io,contextlib,json,glob
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="1"
os.environ.setdefault("MUJOCO_GL","egl")
SIM=os.environ.get("SIMDIR","/home/kt/humanoid/slam_ws/sim"); sys.path.insert(0,SIM); os.chdir(SIM)
import numpy as np
def one(a):
    i,kv=a
    import torch; torch.set_num_threads(1)
    import arms_mission as A
    for k,v in kv.items(): assert hasattr(A,k),k; setattr(A,k,v)
    rng=np.random.default_rng(42)
    for _ in range(i+1):
        sa=int(rng.integers(1,3)); dy=float(rng.uniform(-.03,.03)); sh=(float(rng.uniform(-.15,.15)),float(rng.uniform(-.15,.15)),float(rng.uniform(-5,5)))
    env=A.make_env("warehouse"); mon=A.ContactMonitor(env); box={}; X=[]
    st=A.SCENES["warehouse"]["layout"].STATION["B"] if hasattr(A.SCENES["warehouse"]["layout"],"STATION") else None
    mu=float(np.random.default_rng(2000+i).uniform(.5,.9))
    le=os.environ.get("LOCERR"); files=sorted(glob.glob(le+"/*_loc_err.npy")) if le else None
    def tick(e,ph):
        mon(e,ph)
        if ph in("place_low","lay_flat","release","open","retract"): X.append((e.t,ph,*e.pose))
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            log=A.run_mission(slot_a=sa,dy=dy,seed=100+i,env=env,shift_b=sh,scene="warehouse",on_tick=tick,on_log=lambda l:box.update(l=l),from_b=True,mu=mu,loc_err=files[i%len(files)] if files else None)
        ok,oc,why,st=A.judge(log,mon.hits)
    except Exception as e: log=box.get("l",{}); ok,oc,why=False,"stopped",f"{type(e).__name__} {e}"
    return i,ok,oc,why,log.get("err_aim"),log.get("slot_b"),X,[(k[0],k[1],k[2],round(v[2])) for k,v in mon.hits.items()],log.get("max_in_b")
if __name__=="__main__":
    import multiprocessing as mp
    n=int(sys.argv[1]); kv={k:json.loads(v) for k,v in (q.split("=") for q in sys.argv[2:])}
    lo,hi=int(os.environ.get("LO",0)),n
    E=[];D=[];bad=0;B=[];SW=[];LF=[]
    with mp.get_context("spawn").Pool(int(os.environ.get("NP",5))) as p:
        for r in p.imap(one,[(i,kv) for i in range(lo,hi)]):
            i,ok,oc,why,ea,sb,X,H,mx=r
            if not X or ea is None: print(i,"no set-down",why[:80]); continue
            T=np.array([(a[0],*a[2:]) for a in X]); ph=[a[1] for a in X]
            c,s=np.cos(np.median(T[:,3])),np.sin(np.median(T[:,3])); x=(T[:,1]-T[0,1])*c+(T[:,2]-T[0,2])*s
            at=lambda q: x[ph.index(q)]; j=ph.index("release"); back=x[:j+75].min(); fwd=x[j:].max()-x[j:][:max(1,int(np.argmax(x[j:])))+1].min()
            yl=-(T[:,1]-T[0,1])*s+(T[:,2]-T[0,2])*c; yw=np.degrees(np.unwrap(T[:,3])); e2=min(len(x),j+200); SW.append((abs(yl[j:e2]-np.median(yl[:j])).max(),abs(yw[j:e2]-np.median(yw[:j])).max()))
            LF.append(at('lay_flat'))
            E.append([1000*v for v in ea[:2]]); D.append((at("release")-at("lay_flat"),fwd,mx)); B.append(bool(H) or not ok)
            if os.environ.get("V"): print(f"{i:3d} slot {sb} low->flat {at('lay_flat'):+.3f} flat->rel {at('release')-at('lay_flat'):+.3f} open {at('open'):+.3f} lunge after {fwd:.3f} deepest {mx:.3f} err {ea[0]*1000:+.0f},{ea[1]*1000:+.0f} {'' if ok else 'FAIL '+why[:60]} {H[:3]} side {SW[-1][0]:.3f} turn {SW[-1][1]:.1f}",flush=True)
    E=np.array(E);D=np.array(D)
    print(kv,f"n={len(E)} bad {sum(B)} | aim x {E[:,0].mean():+.0f}±{E[:,0].std():.0f} y {E[:,1].mean():+.0f}±{E[:,1].std():.0f} max {abs(E).max():.0f} | flat->release {D[:,0].mean():+.3f}±{D[:,0].std():.3f} min {D[:,0].min():+.3f} | lunge {D[:,1].mean():.3f} max {D[:,1].max():.3f} | sideways {np.mean([a for a,_ in SW]):.3f} max {max(a for a,_ in SW):.3f} | turn {np.mean([b for _,b in SW]):.1f} max {max(b for _,b in SW):.1f} | touch-low {np.mean(LF):+.3f}±{np.std(LF):.3f} max {max(LF):+.3f} | deepest {D[:,2].mean():.3f} max {D[:,2].max():.3f} over .39: {(D[:,2]>.39).sum()}",flush=True)
