"""Edge-slot set-downs of post_bench/probe.py runs: TRUE clearance of the hands etc.   ps.py [--slot 0|3] RUN..."""
import sys,json,numpy as np
from pathlib import Path
A=sys.argv[1:]; only=None
if A[0]=="--slot": only=int(A[1]); A=A[2:]
q3=lambda v:"%3.0f %3.0f %3.0f"%(np.min(v),np.quantile(v,.1),np.median(v))
print(f"{'run':10s} n ok nb post body board | hand to next tote, smallest: walk-in (min p10 med) lowering | hand to upright: walk-in, lowering | after letting go: next tote, upright | aim err x y mm (3cm) | pelvis at release, reach cm | deepest max med | forward run >6cm max | falls")
for P in A:
    Q=[q for q in json.load(open(P+".json")) if (only is None or q.get("slot_b")==only)]; X=[]; T=[q for q in Q if q.get("gaps_b")]
    for q in T:
        a=np.load(f"{P}_trials/p_{q['idx']}.npy"); b=np.load(f"{P}_trials/trial_{q['idx']:02d}_set_down.npy")
        f=lambda ks,c:1000*a[np.isin(a[:,1],ks),c].min() if np.isin(a[:,1],ks).any() else np.nan
        r=b[b[:,1]==2]; r=r[0] if len(r) else b[-1]; x=100*b[b[:,1]<=3,2]
        X.append((f((1,),3),f((2,3),3),f((1,),2),f((2,3),2),1000*q["err_aim"][0],1000*q["err_aim"][1],100*r[2],100*(r[5]-r[2]),100*q["max_in_b"],(x-np.minimum.accumulate(x)).max(),f((4,5,6),3),f((4,5,6),2)))
    X=np.array(X); c=lambda f:sum(bool(f(q)) for q in T)
    nb=c(lambda q:any("b_tote" in h[2] for h in q["hits"])); po=c(lambda q:any("post" in h[2] for h in q["rack_touch"])); bo=c(lambda q:any(("elbow" in h[1] or "torso" in h[1] or "pelvis" in h[1] or "shoulder" in h[1]) for h in q["rack_touch"])); bd=c(lambda q:any("board" in h[2] or "beam" in h[2] for h in q["rack_touch"]))
    ok3=int(((abs(X[:,4])<=30)&(abs(X[:,5])<=30)).sum())
    print(f"{Path(P).name:10s} {len(Q)} {sum(q['ok'] for q in Q)} {nb} {po} {bo} {bd} | {q3(X[:,0])} , {q3(X[:,1])} | {q3(X[:,2])} , {q3(X[:,3])} | {q3(X[:,10])} , {q3(X[:,11])} | x {X[:,4].mean():+.0f}±{X[:,4].std():.0f} y {X[:,5].mean():+.0f}±{X[:,5].std():.0f} ({ok3}/{len(X)}) | {X[:,6].mean():.1f}±{X[:,6].std():.1f} {X[:,7].mean():.1f}±{X[:,7].std():.1f} | {X[:,8].max():.1f} {np.median(X[:,8]):.1f} | {int((X[:,9]>6).sum())} {X[:,9].max():.1f} | {sum('fell' in q['why'] for q in Q)}")
