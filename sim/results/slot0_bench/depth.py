"""How close the chest comes to the beam (45 cm): depth.py NAME=RUN+RUN ..."""
import sys,json,numpy as np
for a in sys.argv[1:]:
    n,rs=a.split("="); d=np.array([100*q["max_in_b"] for r in rs.split("+") for q in json.load(open(r+".json")) if q.get("max_in_b")]); E=1000*np.array([q["err_aim"][:2] for r in rs.split("+") for q in json.load(open(r+".json")) if q.get("err_aim")])
    print(f"{n:22s} n {len(d)} deepest {d.max():.1f}, 95% {np.percentile(d,95):.1f}, median {np.median(d):.1f} cm; over 38 cm {np.sum(d>38)}, over 40 cm {np.sum(d>40)} | off the aim x {E[:,0].mean():+.0f}±{E[:,0].std():.0f} y {E[:,1].mean():+.0f}±{E[:,1].std():.0f}, within 3 cm {int((np.abs(E)<=30).all(1).sum())}/{len(E)}, within 2 cm {int((np.abs(E)<=20).all(1).sum())}")
