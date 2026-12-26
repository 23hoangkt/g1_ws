"""Whole cycles side by side: cy.py RUN[+RUN2...] ...   Distances of each hand to what is beside it [mm]: worst of a run, over the runs min / 10 % / median."""
import sys,json,os,numpy as np
def load(P):
    out=[]
    for p in P.split("+"):
        for q in json.load(open(p+".json")): out.append((q,np.load(f"{p}_trials/c_{q['idx']}.npy") if os.path.exists(f"{p}_trials/c_{q['idx']}.npy") else np.zeros((0,14))))
    return out
f3=lambda v:"%3.0f %3.0f %3.0f"%(np.min(v),np.quantile(v,.1),np.median(v)) if len(v) else " - "
print(f"{'run':18s} n ok clean | touches: next tote, upright, chest/elbow | LEFT hand to what is beside it: walk-in, lowering, after | RIGHT hand: walk-in, lowering, after | tote yaw at lowering, body yaw, wrong belief [deg] | off the aim x y mm (3 cm) | deepest max med | body forward > 6 cm (max)")
for P in sys.argv[1:]:
    X=load(P); Q=[q for q,_ in X]; nb=sum(any("b_tote" in h[2] for h in q["hits"]) for q in Q); po=sum(any("post" in h[2] for h in q["rack_touch"]) for q in Q); bo=sum(any("hand" not in h[1] and "tote" not in h[1] for h in q["rack_touch"]) for q in Q)
    L=[[],[],[]]; R=[[],[],[]]; Y=[]; F=[]
    for q,a in X:
        if len(a)<50 or q.get("slot_b") not in (0,3,0.0,3.0) or not (a[:,1]==2).any(): continue
        l=np.minimum(a[:,2],a[:,3]); r=np.minimum(a[:,4],a[:,5])
        for k,ph in enumerate(((1,),(2,3,4),(5,6))):
            s=np.isin(a[:,1],ph)
            if s.any(): L[k].append(l[s].min()); R[k].append(r[s].min())
        s=a[:,1]==2; Y.append((np.median(a[s,6]),np.median(a[s,7]),np.median(a[s,8])))
    for q,a in X:
        f=[p for p in P.split("+") if os.path.exists(f"{p}_trials/trial_{q['idx']:02d}_set_down.npy")]
        if f and q.get("err_aim"): b=np.load(f"{f[0]}_trials/trial_{q['idx']:02d}_set_down.npy"); x=100*b[b[:,1]<=2][:,2]; F.append((x-np.minimum.accumulate(x)).max())
    E=np.array([q["err_aim"][:2] for q in Q if q.get("err_aim")])*1000; Y=np.array(Y); F=np.array(F); dm=[100*q["max_in_b"] for q in Q if q.get("max_in_b")]; clean=sum(q["ok"] and not q["rack_touch"] for q in Q)
    print(f"{P:18s} {len(Q)} {sum(q['ok'] for q in Q)} {clean} | {nb} {po} {bo} | "+" , ".join(map(f3,L))+" | "+" , ".join(map(f3,R))+f" | {Y[:,0].mean():+.1f}±{Y[:,0].std():.1f} {Y[:,1].mean():+.1f}±{Y[:,1].std():.1f} {Y[:,2].mean():+.1f}±{Y[:,2].std():.1f} | x {E[:,0].mean():+.0f}±{E[:,0].std():.0f} y {E[:,1].mean():+.0f}±{E[:,1].std():.0f} ({int((np.abs(E)<=30).all(1).sum())}/{len(E)}) | {max(dm):.1f} {np.median(dm):.1f} | {(F>6).sum()} ({F.max():.1f})")
