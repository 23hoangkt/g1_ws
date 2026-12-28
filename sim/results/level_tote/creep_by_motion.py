"""which motion makes the tote creep in the fingers?  circle / straight / on the spot, with friction and solver variants"""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
import sys,math; sys.path.insert(0,'/home/kt/humanoid/slam_ws/sim'); os.chdir('/home/kt/humanoid/slam_ws/sim')
def job(a):
    name,cmdf,mu,opt,secs,st=a
    import numpy as np,torch; torch.set_num_threads(1)
    import mujoco, arms_mission as am
    from arm_reach import GRIP_DZ,set_tote_pose
    from arm_pick import PickEnv
    env=PickEnv(); env.reset(-3.,0.,0.,tote_kg=3.0); env.set_mu(mu); env.d.mocap_pos[env.support_mocap]=(5,5,-1)
    if 'imp' in opt: env.m.opt.impratio=opt['imp']
    if 'grav' in opt: pass
    g=env.d.xpos[env.tote_body]+np.array([0,0,GRIP_DZ]); al=math.radians(st)
    R=np.array([[math.cos(al),0,-math.sin(al)],[0,1,0],[math.sin(al),0,math.cos(al)]])
    set_tote_pose(env,env.tote_qadr,g-R@[0,0,GRIP_DZ],np.array([math.cos(al/2),0,-math.sin(al/2),0]))
    out=[];
    for k in range(int(secs*50)):
        t=k/50; c={'circle+':(.3,0,.3),'circle-':(.3,0,-.3),'straight':(.3,0,0),'back':(-.4,0,0),'spot':(-.1,0,0),'turn+':(-.1,0,.3)}[cmdf]
        if t<4 and 'circle' in cmdf: c=(.3,0,0)
        env.step(c)
        Rt=env.d.xmat[env.tote_body].reshape(3,3); Rh,ph=env.hands_frame(); q=Rt.T@(ph-env.d.xpos[env.tote_body]); out.append((math.degrees(math.asin(Rt[2,0])),1000*q[0],1000*q[2]))
        if env.fell: return name,'FELL',t
    o=np.array(out); return name,[tuple(np.round(o[i:i+100].mean(0),1)) for i in range(0,len(o)-99,700)]
if __name__=='__main__':
    import multiprocessing as mp; from concurrent.futures import ProcessPoolExecutor
    J=[(f'{c} mu{mu} imp{i} st{st}',c,mu,{'imp':i},100,st) for c,mu,i,st in (('circle+',.6,100,12),('circle-',.6,100,12),('spot',.6,100,12),('turn+',.6,100,12),('circle+',.9,100,12),('circle+',.6,1000,12),('circle+',.6,100,0),('circle-',.6,100,0),('circle-',.9,100,12),('straight',.6,100,12),('spot',.6,100,0))]
    with ProcessPoolExecutor(11,mp_context=mp.get_context('spawn')) as ex:
        for r in ex.map(job,J): print(r[0]); print('    ',*r[1:])
