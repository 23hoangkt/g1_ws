import json,sys,numpy as np
from pathlib import Path
RR=Path("/home/kt/humanoid/slam_ws/sim/results"); S=[]
def add(tag,a,q):
    ph=a[:,1]; t=a[:,0]; i=np.where(ph>=1)[0][0]; 
    if i<60 or len(a)<i+70: return
    x=100*a[:,2]; r=np.where(ph>=2)[0][0]; low=a[:i]
    land=np.where((low[:,20]<0.02)&(np.arange(i)>100))[0]; tl=(i-land[0])*.02 if len(land) else 0
    w=x[i:i+80]; m=int(w.argmax()); lo=float(w[:m+1].min())
    y=100*a[:,3]
    S.append(dict(tag=tag,idx=q["idx"],rise=w[m]-lo,xm=w[m],x0=x[i],lo=lo,tm=m*.02,phase=(t[i]%0.8)/0.8,still=tl+(r-i)*.02,tl=tl,lay=(r-i)*.02,vy=(y[i]-y[i-5])/.1,y=y[i]-y[i-40:i].mean(),vx=(x[i]-x[i-10])/.2,pitch=a[i,18],roll=a[i,19],yaw=np.degrees(a[i,4]) if 1 else 0,lean=np.degrees(a[i,10]),reach=100*a[i,12],handz=100*a[i,14],hold=a[i,9],fy=a[i:i+20,16].mean(),fx=a[i:i+20,15].mean(),slot=q["slot_b"],vmax=np.diff(x[i:i+80:5]).max()/.1,hit=any("torso" in h[1] for h in q["rack_touch"])))
for p in ("arms_post","arms_lift"):
    for f in ("","_multiroom","_edge"):
        for q in json.load(open(RR/f"{p}{f}.json")):
            if q.get("err_b") is not None: add(p,np.load(RR/f"{p}{f}_trials"/f"trial_{q['idx']:02d}_set_down.npy"),q)
for P in sys.argv[1:]:
    for q in json.load(open(P+".json")):
        if q.get("err_b") is not None: add(P,np.load(f"{P}_trials/trial_{q['idx']:02d}_set_down.npy"),q)
g=lambda k,s=S:np.array([v[k] for v in s],float)
print("n",len(S),"rise after touch: median %.1f p90 %.1f max %.1f"%tuple(np.quantile(g("rise"),(.5,.9,1))))
for k in ("x0","lo","still","tl","lay","vx","vy","y","pitch","roll","yaw","lean","reach","handz","hold","fx","fy"): print(f"  {k:6s} r with rise {np.corrcoef(g(k),g('rise'))[0,1]:+.2f}  with deepest {np.corrcoef(g(k),g('xm'))[0,1]:+.2f}")
print("by gait phase at touch (8 bins): n, mean rise, mean deepest, share > 41 cm")
b=(g("phase")*8).astype(int)
for j in range(8):
    s=b==j; print(f"   {j/8:.3f}: {s.sum():3d} {g('rise')[s].mean():5.1f} {g('xm')[s].mean():5.1f} {(g('xm')[s]>41).mean():.2f}")
for tag in dict.fromkeys(v["tag"] for v in S):
    s=[v for v in S if v["tag"]==tag]; print(tag,"rise %.1f lo %.1f deepest %.1f >41: %d/%d still %.2f"%(g("rise",s).mean(),g("lo",s).mean(),g("xm",s).mean(),(g("xm",s)>41).sum(),len(s),g("still",s).mean()),"phase hist",np.bincount((g("phase",s)*8).astype(int),minlength=8))
