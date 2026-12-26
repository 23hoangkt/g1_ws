import json,sys,numpy as np
from pathlib import Path
from sdB import rd
def bench(P):
    o=[]
    for q in json.load(open(P+".json")):
        if q.get("err_b") is None: continue
        a=np.load(f"{P}_trials/trial_{q['idx']:02d}_set_down.npy"); o.append(row(a,q))
    return o
def row(a,q):
    ph=a[:,1]; low=a[ph==0]; lay=a[ph==1]; l=low[-1]; x=a[:,2]
    e=lay[-1] if len(lay) else l
    return dict(pitch0=low[0,18],pitch_t=l[18],roll_t=l[19],v=100*(l[2]-low[-10,2])/.18,t_lay=len(lay)*.02,after=100*(x[a[:,0]>=l[0]].max()-l[2]),lay_gain=100*(e[2]-l[2]),xt=100*l[2],xmax=100*x.max(),vrel=100*(e[2]-lay[max(0,len(lay)-10),2])/.18 if len(lay)>10 else 0,pitch_e=e[18],s3=q["slip"][3],mu=q["mu"],hit=any("torso" in h[1] for h in q["rack_touch"]),h=1000*l[20])
if __name__=="__main__":
    R=Path("/home/kt/humanoid/slam_ws/sim/results"); D={}
    for p in ("arms_post","arms_lift"):
        D[p]=[row(np.load(R/f"{p}{f}_trials"/f"trial_{q['idx']:02d}_set_down.npy"),q) for f in ("","_multiroom","_edge") for q in json.load(open(R/f"{p}{f}.json")) if q.get("err_b") is not None]
    for P in ("Fo","Fn","Ft"): D[P]=bench(P)
    for n,r in D.items():
        g=lambda v:np.array([q[v] for q in r],float)
        print(f"{n:10s} n {len(r)} pitch at start {g('pitch0').mean():5.1f}±{g('pitch0').std():.1f} at touch {g('pitch_t').mean():4.1f}±{g('pitch_t').std():.1f} t_lay {g('t_lay').mean():.2f} after-touch gain {g('after').mean():.1f} max {g('after').max():.1f} hits {int(g('hit').sum())} | r(after,pitch_t) {np.corrcoef(g('after'),g('pitch_t'))[0,1]:+.2f} r(after,t_lay) {np.corrcoef(g('after'),g('t_lay'))[0,1]:+.2f} r(after,v) {np.corrcoef(g('after'),g('v'))[0,1]:+.2f} r(after,roll) {np.corrcoef(g('after'),g('roll_t'))[0,1]:+.2f} r(pitch_t,slip) {np.corrcoef(g('pitch_t'),g('s3'))[0,1]:+.2f} r(slip,mu) {np.corrcoef(g('s3'),g('mu'))[0,1]:+.2f}")
    A=[q for r in D.values() for q in r]; g=lambda v:np.array([q[v] for q in A],float)
    names=["pitch_t","v","roll_t","xt","mu","h"]; X=np.column_stack([np.ones(len(A))]+[g(v) for v in names]); c,*_=np.linalg.lstsq(X,g("after"),rcond=None); res=g("after")-X@c
    print("after-touch gain [cm] =",round(c[0],1),{n:round(k,2) for n,k in zip(names,c[1:])},"R2 %.2f"%(1-res.var()/g("after").var()))
    for lo,hi in ((-20,0),(0,3),(3,6),(6,9),(9,20)):
        s=(g("pitch_t")>=lo)&(g("pitch_t")<hi); print(f"  nose up at touch {lo:+d}..{hi:+d} deg: n {s.sum():3d} t_lay {g('t_lay')[s].mean():.2f} s, after-touch gain mean {g('after')[s].mean():.1f} p90 {np.quantile(g('after')[s],.9):.1f}, chest hits {int(g('hit')[s].sum())}")
    for lo,hi in ((0,.3),(.3,.6),(.6,.85),(.85,3)):
        s=(g("t_lay")>=lo)&(g("t_lay")<hi); print(f"  t_lay {lo}..{hi}: n {s.sum():3d} gain {g('after')[s].mean():.1f} hits {int(g('hit')[s].sum())}")
