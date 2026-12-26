import sys,json,numpy as np
for P in sys.argv[1:]:
    o=[]
    for q in json.load(open(P+".json")):
        a=np.load(f"{P}_trials/p_{q['idx']}.npy"); l=a[a[:,1]>=6];
        if not len(l): continue
        t=l[:,0]-l[0,0]; o.append((100*l[t>1.5,8].max(),q["idx"],100*l[(t>1.5)&(t<4.5),8].min()))
    v=np.array([x[0] for x in o]); o.sort(reverse=True); print(f"{P:4s} surge after 1.5 s: mean {v.mean():.1f} sd {v.std():.1f} max {v.max():.1f}  >30: {(v>30).sum()} >35: {(v>35).sum()}  worst {[(x[1],round(float(x[0]),1)) for x in o[:5]]}  furthest back {min(x[2] for x in o):.0f}")
