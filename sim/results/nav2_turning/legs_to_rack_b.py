"""leg.py OUT WORKERS DOMAIN [K=V..] -- idx...  full missions up to the look at Rack B with FAST-LIO2 + Nav2 + people; records every /cmd_vel beside the twist last published in /odom"""
import sys,os,json,time
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
os.environ["MUJOCO_GL"]="egl"; A=sys.argv[1:]; K=A.index("--"); OUT,W,DOM=A[0],int(A[1]),int(A[2]); KV=A[3:K]; IDX=[int(v) for v in A[K+1:]]
SIM=os.environ.get("SIMDIR","/home/kt/humanoid/slam_ws/sim"); sys.path.insert(0,SIM); os.chdir(SIM)
def init(q):
    import arms_mission as am; am._w_domain=q.get()
def job(i):
    import numpy as np,torch; torch.set_num_threads(1)
    import arms_mission as am, nav2_bridge as nb
    for kv in KV: n,v=kv.split("=",1); setattr(am,n,eval(v))
    rec=[]; tw=[0.,0.,0.,0.]
    if not hasattr(nb,"_c"): nb._c,nb._p=nb.Nav2Bridge._on_cmd_vel,nb.Nav2Bridge.publish_state
    def on(self,m): nb._c(self,m); rec.append((tw[0],*self.cmd_vel,*tw[1:]))
    def pub(self,t,pose,vel): tw[:]=[t,*map(float,vel)]; nb._p(self,t,pose,vel)
    nb.Nav2Bridge._on_cmd_vel,nb.Nav2Bridge.publish_state=on,pub
    rng=np.random.default_rng(42)
    for j in range(i+1): sa=int(rng.integers(1,3)); dy=float(rng.uniform(-0.03,0.03)); sh=(float(rng.uniform(-0.15,0.15)),float(rng.uniform(-0.15,0.15)),float(rng.uniform(-5,5)))
    o=dict(use_slam=True,use_nav2=True,localize=True,blocked=False,dynamic=True,stop_before="look_b")
    r=am.batch_trial((i,sa,dy,sh,os.environ.get("SCENE","multiroom"),o,OUT+"_trials",1000+i,float(np.random.default_rng(2000+i).uniform(0.5,0.9))))
    np.save(f"{OUT}_trials/cmd_{i}.npy",np.array(rec,np.float32)); return r
if __name__=="__main__":
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    os.makedirs(OUT+"_trials",exist_ok=True); t0=time.time(); rows=[]; c=mp.get_context("spawn"); q=c.Queue(); [q.put(DOM+k) for k in range(W)]
    with ProcessPoolExecutor(W,mp_context=c,initializer=init,initargs=(q,)) as ex:
        for fu in as_completed([ex.submit(job,i) for i in IDX]):
            r=fu.result(); rows.append(r); print(f"{time.time()-t0:4.0f}s #{r['idx']} {r['outcome']} {r['why'][:80]} hits {r['hits'][:2]} clr {r.get('min_dyn_clear')} t {r.get('t_total')}",flush=True)
            json.dump(rows,open(OUT+".json","w"),default=float)
