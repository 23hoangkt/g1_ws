import sys,json,numpy as np
for P in sys.argv[1:]:
    Q=json.load(open(P+".json"))
    for q in Q:
        a=np.load(f"{P}_trials/p_{q['idx']}.npy"); c=a[(a[:,1]>=3)&(a[:,1]<=5)]; l=a[a[:,1]==6]
        try: k=np.load(f"{P}_trials/c_{q['idx']}.npy"); pk=f"push raw sd first 1 s {k[:50,1].std():.1f} mean {k[:50,1].mean():+.1f} max|filt| {abs(k[:,2]).max():.1f}"
        except Exception: pk=""
        y0=a[0,12]
        print(P,q["idx"],q["why"][:58],"| shift",q.get("cen_mm"),"| pelvis y during closing",f"{100*np.ptp(c[:,9]):.1f} cm yaw {57.3*abs(c[:,10]).max():.1f}","| lift yaw tote",f"{57.3*abs(l[:,14]).max():.1f}" if len(l) else "-","| side gaps at start of closing L R",f"{1000*(c[0,16]-c[0,12]-.2):.0f} {1000*(c[0,12]-c[0,17]-.2):.0f}",pk)
