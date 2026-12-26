import sys,json,numpy as np
from sdP import row
base=None
for P in sys.argv[1:]:
    Q=json.load(open(P+".json")); r={q["idx"]:row(np.load(f"{P}_trials/trial_{q['idx']:02d}_set_down.npy"),q) for q in Q if q.get("err_b") is not None}
    base=base or r; K=[k for k in r if k in base]; g=lambda v:np.array([r[k][v] for k in K],float); E=np.array([q["err_aim"][:2] for q in Q if q.get("err_b") is not None])*1000
    b=np.array([base[k]["xmax"] for k in K]); d=g("xmax")-b
    nb=lambda w:sum(any(h[2].startswith("b_tote") and h[0] in w for h in q["hits"]) for q in Q)
    print(f"{P:6s} n {len(K)} ok {sum(q['ok'] for q in Q)}/{len(Q)} | chest/elbow on rack {sum(any(('torso' in h[1] or 'elbow' in h[1]) for h in q['rack_touch']) for q in Q)} hand {sum(any('hand' in h[1] and h[2].startswith('b_') for h in q['rack_touch']) for q in Q)} next tote {nb(('place_adv','place_low'))}+{nb(('lay_flat','release','open','retract'))} | deepest mean {g('xmax').mean():.1f} p90 {np.quantile(g('xmax'),.9):.1f} max {g('xmax').max():.1f} >40 {int((g('xmax')>40).sum())} (paired {d.mean():+.1f}, t {d.mean()/max(1e-9,d.std()/len(d)**.5):+.1f}) | after touch mean {g('after').mean():.1f} p90 {np.quantile(g('after'),.9):.1f} >8 {int((g('after')>8).sum())} | lay {g('t_lay').mean():.2f}s | aim x {E[:,0].mean():+.0f}±{E[:,0].std():.0f} y {E[:,1].mean():+.0f}±{E[:,1].std():.0f} 3cm {(abs(E).max(1)<30).sum()}")
