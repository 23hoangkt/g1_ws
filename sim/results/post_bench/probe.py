"""Bench for the slots next to an upright: replays recorded localization errors, starts in front of Rack B, and logs every tick the TRUE clearance of the
hands / elbows / tote to the upright AND to the neighbouring tote (which does not collide in the simulation).
usage: probe.py DEVDIR OUT N_WORKERS [NAME=VALUE ...] -- idx idx ..."""
import sys, os, json, time
a=sys.argv[1:]
DEV,OUT,W=a[0],a[1],int(a[2]); k=a.index("--"); KV=a[3:k]; IDX=[int(v) for v in a[k+1:]]
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
os.environ["MUJOCO_GL"]="egl"
sys.path.insert(0,DEV)
import numpy as np
PH=("place_raise","place_adv","place_low","lay_flat","release","open","retract")
COLS="t ph hand_post hand_nb elbow_post elbow_nb tote_post tote_nb pel_x pel_y pel_yaw pel_roll tote_x tote_y tote_z tote_roll tote_pitch tote_yaw outer_y tip_y hand_tilt_x hand_tilt_z hand_x".split()
def job(i):
    import mujoco, arms_mission as am, layout as L, math
    from pathlib import Path
    for kv in KV:
        n,v=kv.split("=",1); setattr(am,n,eval(v))
    if not hasattr(am,'_CM0'): am._CM0=am.ContactMonitor
    class Probe(am._CM0):
        def __init__(s,env):
            super().__init__(env); s.rows=[]; Probe.last=s; m=env.m
            g=lambda n: mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,n)
            b=lambda n: mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,n)
            s.col=lambda bn:[q for q in range(m.ngeom) if m.geom_bodyid[q]==b(bn) and m.geom_contype[q]][0]
            s.H={"left":s.col("left_wrist_roll_rubber_hand"),"right":s.col("right_wrist_roll_rubber_hand")}
            s.E={"left":s.col("left_elbow_link"),"right":s.col("right_elbow_link")}
            s.V={}
            for sd,q in s.H.items():
                mid=m.geom_dataid[q]; s.V[sd]=m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]].astype(float)
            s.post={0:g("b_rack_post_0"),3:g("b_rack_post_2")}; s.nb={0:g("b_tote_1_1"),3:g("b_tote_1_2"),1:g("b_tote_1_0"),2:g("b_tote_1_1")}; s.post.update({1:g("b_tote_1_2"),2:g("b_tote_1_3")}); s.vis=lambda q:m.geom_group[q]==0; s.g=g; s.slot=None
        def __call__(s,env,ph):
            super().__call__(env,ph)
            if ph not in PH: return
            m,d=env.m,env.d
            if s.slot is None:
                s.slot=S[i]
            o=s.slot; out="right" if o==0 else "left"; inn="left" if o==0 else "right"; sg=-1.0 if o==0 else 1.0
            f=np.zeros(6); D=lambda a_,b_: mujoco.mj_geomDistance(m,d,a_,b_,0.3,f) if s.vis(b_) else 0.3
            bb=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,"b_station"); R=d.xmat[bb].reshape(3,3); p0=d.xpos[bb]
            to=lambda p:(np.asarray(p)-p0)@R
            q=s.H[out]; v=to(d.geom_xpos[q]+s.V[out]@d.geom_xmat[q].reshape(3,3).T)
            pel=to(d.xpos[env.pelvis]); Rp=R.T@d.xmat[env.pelvis].reshape(3,3); t=to(d.xpos[env.tote_body]); Rt=R.T@d.xmat[env.tote_body].reshape(3,3)
            h=[h_ for h_ in env.hands if h_.side==out][0]; c,n,l=h.plate(d); n=R.T@n
            near=v[(v[:,0]>0.545)&(v[:,0]<0.615)]
            s.rows.append((env.t,PH.index(ph),D(q,s.post[o]),D(s.H[inn],s.nb[o]),D(s.E[out],s.post[o]),D(s.E[inn],s.nb[o]),D(env.tote_geom,s.post[o]),D(env.tote_geom,s.nb[o]),
               pel[0],sg*pel[1],sg*math.atan2(Rp[1,0],Rp[0,0]),sg*math.asin(Rp[2,1]),t[0],sg*t[1],t[2],sg*math.asin(Rt[2,1]),math.asin(Rt[2,0]),sg*math.atan2(Rt[1,0],Rt[0,0]),
               (sg*near[:,1]).max() if len(near) else np.nan, sg*to(c)[1], math.asin(np.clip(n[2],-1,1)), math.asin(np.clip(n[0],-1,1)), v[:,0].max()))
    am.ContactMonitor=Probe; am._w_domain=0
    rng=np.random.default_rng(42)
    for j in range(i+1):
        slot_a=int(rng.integers(1,3)); dy=float(rng.uniform(-0.03,0.03)); sh=(float(rng.uniform(-0.15,0.15)),float(rng.uniform(-0.15,0.15)),float(rng.uniform(-5,5)))
    files=sorted(str(f) for f in Path("/home/kt/humanoid/slam_ws/sim/results/arms_ride_multiroom_trials").glob("*_loc_err.npy"))+sorted(str(f) for f in Path("/home/kt/humanoid/slam_ws/sim/results/arms_guard2_multiroom_trials").glob("*_loc_err.npy"))
    opts=dict(use_slam=False,use_nav2=False,localize=False,blocked=False,dynamic=False,from_b=True,loc_err=files[i%len(files)])
    r=am.batch_trial((i,slot_a,dy,sh,"multiroom",opts,OUT+"_trials",None,float(np.random.default_rng(2000+i).uniform(0.5,0.9))))
    np.save(f"{OUT}_trials/p_{i}.npy",np.array(Probe.last.rows,np.float32)); r["slot_pred"]=S[i]
    return r
S={int(k_):v["slot"] for k_,v in json.load(open(os.path.dirname(os.path.abspath(__file__))+"/slots.json")).items()}
if __name__=="__main__":
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    os.makedirs(OUT+"_trials",exist_ok=True); t0=time.time(); rows=[]
    with ProcessPoolExecutor(W,mp_context=mp.get_context("spawn")) as ex:
        for n_,fu in enumerate(as_completed([ex.submit(job,i) for i in IDX]),1):
            r=fu.result(); rows.append(r); print(f"[{n_}/{len(IDX)}] {time.time()-t0:4.0f}s #{r['idx']} slot {r.get('slot_b')} {r['outcome']} err {[round(1000*v) for v in r.get('err_b') or []]} {r['why'][:80]} touch {[(h[0],h[1][:14],h[2][7:],h[5]) for h in r['rack_touch']]}",flush=True)
            json.dump(sorted(rows,key=lambda q:q["idx"]),open(OUT+".json","w"))
