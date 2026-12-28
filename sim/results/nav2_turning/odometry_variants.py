"""kin.py -- real Nav2, kinematic robot whose hips sway as measured in the simulator; what /odom says about its turn rate is the only thing that changes"""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="1"
import sys,math,time,json; SIM='/home/kt/humanoid/slam_ws/sim'; sys.path.insert(0,SIM)
Q=os.path.dirname(os.path.abspath(__file__))
def job(a):
    import numpy as np
    dom,name,twist,closed,start,goal,seed=a
    from pathlib import Path
    import nav2_bridge as nb
    d=Path(Q)/'kin'; d.mkdir(exist_ok=True); p=nb.DEFAULT_PARAMS
    if closed is not None:
        s=open(p).read().replace('      simulate_ahead_time: 1.0\n','      simulate_ahead_time: 1.0\n      closed_loop: %s\n'%closed,1); p=d/f'p_{dom}.yaml'; p.write_text(s)
    z=np.load(Q+'/sway.npz'); W,Y=z['w'],z['yaw']; off=seed*37
    b=nb.Nav2Bridge(dom,Path(SIM)/'maps'/'multiroom.yaml' if (Path(SIM)/'maps'/'multiroom.yaml').exists() else __import__('nav2_maps').MAPS_DIR/'multiroom.yaml',params_file=p,log_dir=d)
    for k in range(3):
        try: b.start(0.0,start,0.0,timeout=30); break
        except RuntimeError: pass
    else: return name,None
    x,y,yaw=start; v=w=0.0; vf=wf=0.0; hist=[]; rec=[]; sent=False; t0=1.0; wall=time.time(); done=None
    for k in range(int(60/.02)):
        t=t0+k*.02; i=(k+off)%len(W); pose=(x,y,yaw+Y[i])
        meas=(v,0.0,w+W[i]); hist.append(meas); m={'measured':meas,'still':(0.,0.,0.),'mean':tuple(np.mean(hist[-40:],axis=0)),'carried':(vf,0.0,wf)}[twist]
        b.publish_state(t,pose,m)
        if k==25: b.send_goal(t,*goal)
        st=b.spin_nav(0.0) if k%2==0 else None
        c=b.cmd_vel; vf+=np.clip(c[0]-vf,-.02,.02); wf+=np.clip(c[2]-wf,-.04,.04)         # the mission's own ramp of commands
        v+=(vf-v)*.02/.3; w+=(0.9*wf-w)*.02/.3
        x+=v*math.cos(yaw)*.02; y+=v*math.sin(yaw)*.02; yaw+=w*.02
        rec.append((t,*c[::2],x,y,yaw,meas[2]))
        if k>25 and math.hypot(x-goal[0],y-goal[1])<.42: done=t; break
        dt=wall+(k+1)*.02/1.2-time.time()
        if dt>0: time.sleep(dt)
    b.stop(); r=np.array(rec); s=(abs(r[:,1])<.02)&(abs(r[:,2])>.03)
    return name,(done or 99.)-1.5,s.sum()*.02,float(np.mean(np.sign(r[1:,2])!=np.sign(r[:-1,2]))*50),float(np.std(r[s,2])) if s.any() else 0,float(np.max(abs(r[:,2])))
if __name__=='__main__':
    import multiprocessing as mp; from concurrent.futures import ProcessPoolExecutor; import numpy as np
    starts=[((-6.6,5.7,math.radians(87-90*0)),(-1.5,8.2)),((-6.6,5.7,math.radians(0)),(-1.5,8.2)),((-5.5,1.8,math.radians(180)),(-1.5,8.2)),((-6.8,3.7,math.radians(160)),(-1.5,8.2))]
    V=[('measured (as now)','measured',None),('closed_loop false','measured','false'),('mean of a gait period','mean',None),('command carried out','carried',None),('both','carried','false')]
    if len(sys.argv)>1: V=[V[int(q)] for q in sys.argv[1:]]
    J=[]; 
    for q,(s,g) in enumerate(starts):
        for n,tw,cl in V:
            for sd in (1,2): J.append((100+len(J)%100,n,tw,cl,s,g,sd))
    R={}
    with ProcessPoolExecutor(8,mp_context=mp.get_context('spawn')) as ex:
        for j,r in zip(J,ex.map(job,J)): R.setdefault(j[1],[]).append((starts.index((j[4],j[5])),r[1:]))
    print('%-24s %s'%('odometry says','per start (2 runs each): time to goal s / turning on the spot s / sign flips per s / |w| max'))
    for n,v in R.items(): print('%-24s'%n,'  '.join('%5.1f/%4.1f/%3.1f/%.2f'%(q[1][0],q[1][1],q[1][2],q[1][4]) if q[1][0] else 'no start' for q in v))
