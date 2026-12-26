"""Runs at the inner slots: inn.py RUN ..."""
import sys,json,os,numpy as np
for P in sys.argv[1:]:
    Q=json.load(open(P+".json")); E=1000*np.array([q["err_aim"][:2] for q in Q if q.get("err_aim")]); F=[];H=[]
    for q in Q:
        f=f"{P}_trials/trial_{q['idx']:02d}_set_down.npy"
        if os.path.exists(f): b=np.load(f); x=100*b[b[:,1]<=2][:,2]; F.append((x-np.minimum.accumulate(x)).max())
        f=f"{P}_trials/c_{q['idx']}.npy"
        if os.path.exists(f) and q.get("slot_b") in (1,2): a=np.load(f); a=a[a[:,1]>=1]; H.append(a[:,2:6].min())
    F=np.array(F); print(f"{P:5s} n {len(Q)} ok {sum(q['ok'] for q in Q)} clean {sum(q['ok'] and not q['rack_touch'] for q in Q)} | off the aim x {E[:,0].mean():+.0f}±{E[:,0].std():.0f} y {E[:,1].mean():+.0f}±{E[:,1].std():.0f} mm, within 3 cm {int((np.abs(E)<=30).all(1).sum())}/{len(E)} | deepest {100*max(q.get('max_in_b') or 0 for q in Q):.1f} cm | forward > 6 cm {(F>6).sum()} (max {F.max():.1f}) | smallest clearance of a hand {np.min(H) if H else np.nan:.0f} mm")
