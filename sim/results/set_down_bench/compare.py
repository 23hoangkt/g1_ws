"""paired comparison of two replay batches: lunge (forward travel after the furthest-back point), deepest place, chest/elbow contacts, 3 cm"""
import json,sys,numpy as np
def load(P):
    O={}
    for r in json.load(open(P+".json")):
        try: a=np.load(f"{P}_trials/trial_{r['idx']:02d}_set_down.npy")
        except FileNotFoundError: continue
        x=100*a[a[:,1]<=3,2]; back=np.minimum.accumulate(x); 
        t=r.get("rack_touch") or []; body=[h for h in t if any(k in str(h[1]) for k in ("torso","elbow","shoulder","pelvis","waist"))]
        hand=[h for h in t if h not in body]
        e=r.get("err_b") or [9,9]
        O[r["idx"]]=dict(l=(x-back).max(),deep=x.max(),body=max([h[-1] for h in body],default=0),hand=max([h[-1] for h in hand],default=0),in3=max(abs(e[0]),abs(e[1]))<.03,ex=1e3*e[0],ey=1e3*e[1],ok=r["ok"],placed=r["outcome"]=="placed")
    return O
A,B=load(sys.argv[1]),load(sys.argv[2]); K=sorted(set(A)&set(B)); print("paired set-downs:",len(K))
from math import comb
def mc(b,c): n=b+c; return min(1.0,2*sum(comb(n,i) for i in range(min(b,c)+1))/2**n) if n else 1.0
for n,f in (("lunge>6cm",lambda r:r["l"]>6),("lunge>10cm",lambda r:r["l"]>10),("deepest>42cm",lambda r:r["deep"]>42),("body touched rack",lambda r:r["body"]>0),("hand touched rack",lambda r:r["hand"]>0),("within 3cm",lambda r:r["in3"]),("trial ok",lambda r:r["ok"])):
    a=np.array([bool(f(A[k])) for k in K]); b=np.array([bool(f(B[k])) for k in K])
    print(f"{n:18s} old {a.sum():3d}/{len(K)}  new {b.sum():3d}/{len(K)}   only old {int((a&~b).sum())}, only new {int((b&~a).sum())}, McNemar p={mc(int((a&~b).sum()),int((b&~a).sum())):.3f}")
for n in ("l","deep","body","hand","ex","ey"):
    a=np.array([A[k][n] for k in K]); b=np.array([B[k][n] for k in K]); print(f"{n:5s} old mean {a.mean():6.1f} sd {a.std():5.1f} p50 {np.median(a):6.1f} p95 {np.percentile(a,95):6.1f} max|.| {abs(a).max():6.1f} | new mean {b.mean():6.1f} sd {b.std():5.1f} p50 {np.median(b):6.1f} p95 {np.percentile(b,95):6.1f} max|.| {abs(b).max():6.1f}")
print("new worst lunge:",[(k,round(B[k]["l"],1),round(A[k]["l"],1)) for k in sorted(K,key=lambda k:-B[k]["l"])[:8]]); print("old worst:",[(k,round(A[k]["l"],1),round(B[k]["l"],1)) for k in sorted(K,key=lambda k:-A[k]["l"])[:8]])
print("body hits old",[(k,A[k]["body"]) for k in K if A[k]["body"]],"new",[(k,B[k]["body"]) for k in K if B[k]["body"]])
