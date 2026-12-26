"""Hold command of the walking policy as a function of where the arms hold the 3 kg tote: c(x, z) for vx, vy, wz (feed-forward of arm_place.FFDock).

The integrating servo holds the robot in place for 18 s at each arm pose; the mean command of the last 6 s is the answer.  Replaces the open-loop fit of
ff_calib.py (2026-12-20), which was off by 0.08-0.10 m/s after the palms moved on 2026-12-22.   Usage: ../venv/bin/python ff_hold_calib.py  (~10 s)"""
import os,sys,json,multiprocessing as mp
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); os.chdir(HERE)
import numpy as np, torch; torch.set_num_threads(1)
from arm_pick import PickEnv,FF_CARRY
from arm_place import FFDock,PLACE_PARAMS,ff_terms
from dock_domain import Goal,Params
def run(rel):
    env=PickEnv(); env.reset(-3.,0,0,tote_kg=3.0); env.d.mocap_pos[env.support_mocap]=(5,5,-1)
    c=FFDock(env,Goal(-3.,0,0),"pi_avg",Params(**PLACE_PARAMS),dt=.02); c.i[:]=FF_CARRY
    for _ in range(150): env.step(c.step(env.pose))
    t0=env.hold_target.copy(); t1=env.target_for(np.array(rel),0.0)
    for k in range(250): env.hold_target=t0+(t1-t0)*(k+1)/250; env.step(c.step(env.pose))
    U=[];R=[];X=[];V=[]
    for _ in range(900):
        u=c.step(env.pose); env.step(u); U.append(u); R.append(env.held_in_pelvis()); X.append(env.pose[0])
        if env.fell: return rel,None
    U=np.array(U[-300:]);R=np.array(R[-300:]);X=np.array(X)
    v=(X[-40:].mean()-X[-340:-300].mean())/6.0
    return rel,(R.mean(0).tolist(),U.mean(0).tolist(),float(v))
if __name__=="__main__":
    J=[(x,0.,z) for x in (.28,.32,.36,.40) for z in (.06,.10,.15,.20,.25,.31)]+[(.24,0.,z) for z in (.25,.31,.37)]+[(x,0.,z) for x in (.28,.34) for z in (.37,.41)]
    with mp.get_context("spawn").Pool(10) as p: O=list(p.imap(run,J))
    A=[];B=[];rows=[]
    for rel,o in O:
        if o is None: print(rel,"FELL"); continue
        r,u,v=o; rows.append(dict(cmd=rel,rel=r,hold=u,drift=v))
        print(f"cmd {rel} actual x {r[0]:.3f} z {r[2]:.3f}: hold vx {u[0]:+.3f} vy {u[1]:+.3f} wz {u[2]:+.3f}  residual drift {v:+.4f} m/s")
        if abs(v)<.0065: A.append(ff_terms(r[0],r[2])); B.append(u)
    A,B=np.array(A),np.array(B); K,*_=np.linalg.lstsq(A,B,rcond=None)
    print(f"c = K . (1, x, z, z^2, x z, x^2), {len(A)} poses (x, z = middle of the hands)")
    for n,k,e in zip(("vx","vy","wz"),K.T,(A@K-B).T): print(f"  {n}: ({', '.join(f'{q:+.3f}' for q in k)})   residual sd {e.std():.4f}, max {abs(e).max():.4f}")
    print("FF_K = np.array(["+", ".join("["+", ".join(f"{q:.3f}" for q in k)+"]" for k in K.T)+"])")
    json.dump(dict(rows=rows,K=K.T.tolist()),open("results/ff_hold_calib.json","w"),indent=1)
