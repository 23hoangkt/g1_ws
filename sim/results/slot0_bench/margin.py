"""Smallest clearance of a whole run (both hands, walk-in to the way out) and what an extra sideways error of s mm would make of it: margin.py NAME=RUN+RUN ..."""
import sys,json,os,numpy as np
from math import erf
P=lambda m,s:0.5*(1-erf(m/s/2**0.5))
for a in sys.argv[1:]:
    n,rs=a.split("="); M=[];PH=[];D=[]
    for r in rs.split("+"):
        for q in json.load(open(r+".json")):
            f=f"{r}_trials/c_{q['idx']}.npy"
            if not os.path.exists(f): continue
            b=np.load(f); b=b[b[:,1]>=1]
            if len(b)==0: continue
            # left hand: columns 2 (tote) 3 (post); right hand: 4 (tote) 5 (post)
            L=np.minimum(b[:,2],b[:,3]); R=np.minimum(b[:,4],b[:,5]); M.append((L.min(),R.min())); PH.append([min(np.minimum(L,R)[b[:,1]==p].min() if (b[:,1]==p).any() else 999 for p in ph) for ph in ((1,),(2,3,4),(5,6))]); D.append(100*b[:,9].max() if b.shape[1]>9 else 0)
    M=np.array(M); w=M.min(1); PH=np.array(PH)
    print(f"{n:26s} n {len(w)} smallest of a run: min {w.min():.0f}  5% {np.percentile(w,5):.0f}  10% {np.percentile(w,10):.0f}  median {np.median(w):.0f} mm | runs under 5 mm {np.sum(w<5)}, under 10 mm {np.sum(w<10)}, under 15 mm {np.sum(w<15)} | expected touches in 100 runs with an extra error of 5 / 10 mm:",*[f"{100*np.mean([max(P(l,s),0)+P(r,s) for l,r in M]):.1f}" for s in (5,10)],"| by phase, 5 %%: walk-in %.0f lowering %.0f after %.0f"%tuple(np.percentile(PH,5,axis=0)))
