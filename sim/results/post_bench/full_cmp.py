"""Paired comparison of the full batches: arms_ride* (before) and arms_post* (after)."""
import json, numpy as np
from pathlib import Path
R = Path(__file__).resolve().parent.parent
L = lambda f: {q["idx"]: q for q in json.load(open(R / f"{f}.json"))}
def line(name, Q):
    pl = [q for q in Q if q.get("err_b") is not None]; e = [q for q in pl if q["slot_b"] in (0, 3)]
    ht = lambda q, w: [h for h in q["rack_touch"] if w(h)]
    hand = lambda h: "hand" in h[1]; body = lambda h: "hand" not in h[1] and "tote" not in h[1]
    E = np.array([q.get("err_aim") or q["err_b"][:2] for q in pl])[:, :2] * 1000; C = np.array([q["err_b"][:2] for q in pl]) * 1000
    N = lambda S, w: (sum(bool(ht(q, w)) for q in S), max([h[5] for q in S for h in ht(q, w)], default=0))
    print(f"{name:26s} ok {sum(q['ok'] for q in Q)}/{len(Q)} placed {len(pl)} | edge slots {len(e)}: hand on rack {N(e,hand)} | inner {len(pl)-len(e)}: hand {N([q for q in pl if q not in e],hand)} | body {N(Q,body)} tote {N(Q,lambda h:'tote' in h[1])}"
          f" | shelf tote hit {sum(any('tote_1_' in h[2] for h in q['hits']) for q in Q)} | aim x {E[:,0].mean():+.0f}+-{E[:,0].std():.0f} y {E[:,1].mean():+.0f}+-{E[:,1].std():.0f}, 3cm {(abs(E).max(1)<30).sum()}/{len(pl)} | centre 3cm {(abs(C).max(1)<30).sum()} | deepest {100*max(q['max_in_b'] for q in pl):.1f} med {100*np.median([q['max_in_b'] for q in pl]):.1f} | tries>1 {sum(q.get('tries',1)>1 for q in Q)} | t {np.median([q['t_end'] if 't_end' in q else 0 for q in Q]):.0f}")
if __name__ == "__main__":
    for a, b in (("arms_ride", "arms_post"), ("arms_ride_multiroom", "arms_post_multiroom")):
        A, B = L(a), L(b); line(a, A.values()); line(b, B.values())
    line("arms_post_edge (new)", L("arms_post_edge").values())
    allq = [q for f in ("arms_post", "arms_post_multiroom", "arms_post_edge") for q in L(f).values()]; line("ALL after", allq); line("ALL before", [q for f in ("arms_ride", "arms_ride_multiroom") for q in L(f).values()])
    print("\nevery contact after:")
    for f in ("arms_post", "arms_post_multiroom", "arms_post_edge"):
        for q in L(f).values():
            if q["hits"] or q["rack_touch"] or not q["ok"]: print(f, q["idx"], "A", q["slot_a"], "B", q.get("slot_b"), "ok" if q["ok"] else "FAIL", q["why"][:90], "| hits", q["hits"], "| rack", q["rack_touch"])
