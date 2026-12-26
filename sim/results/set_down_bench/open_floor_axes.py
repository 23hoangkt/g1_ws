"""which axes may the hands hold still in the world?  axes string: letters x y z r = held in the world, the others move with the pelvis"""
import os,sys,multiprocessing as mp
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
H="/tmp/claude-1000/-home-kt-humanoid/27abe87c-12ca-41a6-9265-2905ac8343ab/scratchpad/devL/sim"; sys.path.insert(0,H); os.chdir(H)
import numpy as np, torch; torch.set_num_threads(1)
from arm_pick import PickEnv,FF_CARRY
from arm_place import FFDock,PLACE_PARAMS,hold_command
from dock_domain import Goal,Params
def Rz(a): c,s=np.cos(a),np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def Ry(a): c,s=np.cos(a),np.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def run(job):
    rel,(axes,still,gain,off),ff,extra=job
    env=PickEnv(); env.reset(-3.,0,0,tote_kg=3.0); env.d.mocap_pos[env.support_mocap]=(5,5,-1)
    P=dict(PLACE_PARAMS,kp=.3,ki=.05,kpw=.8)
    c=FFDock(env,Goal(-3.,0,0),"pi_avg",Params(**P),dt=.02); c.i[:]=FF_CARRY
    for _ in range(150): env.step(c.step(env.pose))
    t0=env.hold_target.copy(); t1=env.target_for(np.array([rel[0],0,rel[1]]),0.0)
    for k in range(150): env.hold_target=t0+(t1-t0)*(k+1)/150; env.step(c.step(env.pose))
    U=[];FFm=[];PT=[];RT=[];RL=[];PR=[]
    for _ in range(450+extra):
        u=c.step(env.pose); env.step(u); U.append(u); r=env.held_in_pelvis(); FFm.append(hold_command(r[0],r[2])); p,R=env.held_tote(); PT.append(p); RT.append(R)
        Rp=env.d.xmat[env.pelvis].reshape(3,3); yp=env.pose[2]; RL.append(Rz(-yp)@(p-env.d.xpos[env.pelvis])); PR.append(Rp.T@R)
    u0=np.mean(U[-160:],axis=0); b0=u0-np.mean(FFm[-160:],axis=0); X=[]; Rx=[]
    p0=np.mean(PT[-40:],axis=0); rl=np.mean(RL[-40:],axis=0)
    pitch=np.mean([np.arcsin(R[2,0]) for R in RT[-40:]]); yaw=np.mean([np.arctan2(R[1,0],R[0,0]) for R in RT[-40:]])
    R0=Rz(yaw)@Ry(-pitch)
    for k in range(200):
        r=env.held_in_pelvis()
        u=(hold_command(r[0],r[2])+b0) if ff=="meas" else u0.copy()
        if axes!="-":
            body=env.d.xpos[env.pelvis]+Rz(env.pose[2])@rl
            p=np.where([a in axes for a in "xyz"],p0,body)
            R=R0 if "r" in axes else Rz(env.pose[2]-yaw)@R0
            env.servo_held(p,R,step_max=.03,still=[float(q) for q in still],gain=gain)
        u[0]+=off; env.step(u); X.append(env.pose[0]); Rx.append(r[0])
        if env.fell: return job,None
    return job,(np.array(X)-X[0],np.array(Rx))
if __name__=="__main__":
    ph=[0,5,10,15,20,25,30,35]; REL=(.32,.40)
    a,b=.02,.12
    C=[((x),"fix") for x in (("xyzr","001111",(a,a,b,b,b,b),0),("xyzr","001000",(a,a,b,a,a,a),0),("xyzr","000111",(a,a,a,b,b,b),0),("xyzr","000000",(a,a,b,b,b,b),0),("xyzr","001111",(.05,.05,b,b,b,b),0),
       ("xyzr","011111",(a,b,b,b,b,b),0),("xyzr","011111",(a,b,b,b,b,b),-.053),("xyzr","111111",(b,)*6,-.053),("xyzr","010000",(a,b,a,a,a,a),-.053),("xyzr","000000",(a,)*6,0))]
    J=[(REL,a,ff,p) for a,ff in C for p in ph]
    with mp.get_context("spawn").Pool(11) as p: O=dict(p.imap_unordered(run,J))
    T=[19,39,49,59,74,99,124,149,174,199]
    print("t =",[round((q+1)*.02,1) for q in T])
    for a,ff in C:
        D=np.array([100*O[(REL,a,ff,p)][0] for p in ph if O[(REL,a,ff,p)]])
        print(f"world: {a[0]:4s} {a[1]} {str(a[2]):38s} {a[3]} ff {ff:5s} n={len(D)} x:"," ".join(f"{v:6.1f}" for v in D.mean(0)[T]),"  sd:"," ".join(f"{v:4.1f}" for v in D.std(0)[T]))
