import json,sys,numpy as np
for P in sys.argv[1:]:
    R=json.load(open(P+".json")); D=[];T=[];tx=[];Ls=[]
    for q in R:
        a=np.load(f"{P}_trials/trial_{q['idx']:02d}_set_down.npy"); x=100*a[:,2]; k=a[:,1]
        D.append(x.max()); T.append(x[k==0][-1]); tx.append(100*a[k==0][-1,5]); xx=x[k<=3]; Ls.append((xx-np.minimum.accumulate(xx)).max())
    D=np.array(D); print(f"{P.split('/')[-1]:6s} n={len(D)} deepest med {np.median(D):.1f} p90 {np.percentile(D,90):.1f} max {D.max():.1f} >40cm {(D>40).sum()} | body at touch {np.median(T):.1f} | tote x at touch {np.median(tx):.1f} | lunge med {np.median(Ls):.1f} p90 {np.percentile(Ls,90):.1f} max {max(Ls):.1f}")
