"""Full batches side by side: full_cmp.py [PREFIX ...] (default: arms_post = before, arms_lift = lift only, arms_lift2 = lift + grip point + following the first hand).
`clean` = the mission succeeded AND no part of the body (chest, elbow, leg) touched a rack: the judge only reports rack contacts, it does not fail a run for them."""
import json, sys, numpy as np
from pathlib import Path
R = Path(__file__).resolve().parent.parent
F = ("", "_multiroom", "_edge")
PICK = ("pick_", "touch", "grasp", "lift", "back_out", "carry_pose", "turn_a", "leave_a")
P = sys.argv[1:] or ["arms_post", "arms_lift", "arms_lift2"]
load = lambda p, fs=F: {(f, q["idx"]): q for f in fs if (R / f"{p}{f}.json").exists() for q in json.load(open(R / f"{p}{f}.json"))}
body = lambda q: any("hand" not in h[1] and "tote" not in h[1] for h in q["rack_touch"])
at_a = lambda q: [h for h in q["hits"] + q["rack_touch"] if h[0].startswith(PICK)]
def line(n, Q):
    pl = [q for q in Q if q.get("err_b") is not None]; e = [q for q in pl if q["slot_b"] in (0, 3)]
    if not pl: return print(n, "nothing placed", len(Q))
    E = np.array([q["err_aim"][:2] for q in pl]) * 1000
    fmax = lambda w: max([h[5] for q in Q for h in q["hits"] + q["rack_touch"] if w(h)], default=0)
    print(f"{n:22s} ok {sum(q['ok'] for q in Q)}/{len(Q)} clean {sum(q['ok'] and not body(q) for q in Q)}/{len(Q)} | A: neighbour tote {sum(any('tote_1_' in h[2] for h in at_a(q)) for q in Q)} | B: neighbour tote {sum(any('tote_1_' in h[2] and not h[0].startswith(PICK) for h in q['hits']) for q in Q)}"
          f", chest/elbow on rack {sum(body(q) for q in Q)} (max {fmax(lambda h: 'rack_' in h[2] and 'hand' not in h[1] and 'tote' not in h[1]):.0f} N), hand on rack {sum(any('hand' in h[1] for h in q['rack_touch']) for q in Q)}, edge slots touching anything {sum(any(not h[0].startswith(PICK) for h in q['rack_touch'] + q['hits']) for q in e)}/{len(e)}"
          f" | other contacts {sum(any('tote_1_' not in h[2] for h in q['hits']) for q in Q)} | aim x {E[:,0].mean():+.0f}+-{E[:,0].std():.0f} y {E[:,1].mean():+.0f}+-{E[:,1].std():.0f} max {abs(E).max():.0f}, 3 cm {(abs(E).max(1)<30).sum()}/{len(pl)} | body at B deepest {100*max(q['max_in_b'] for q in pl):.1f}, median {100*np.median([q['max_in_b'] for q in pl]):.1f}"
          f" | retries {sum(q['tries']>1 for q in Q)} | slip max {max(1000*max(abs(v) for v in q['slip'][:3]) for q in pl):.0f} mm | time {np.median([q['t_total'] for q in pl]):.0f} s")
D = {p: load(p) for p in P}
for p in P: line(p, list(D[p].values()))
for f in F:
    for p in P: line(p + (f or "_multistory"), [q for k, q in D[p].items() if k[0] == f])
for p in P:
    new = load(p, ("_new",))
    if new: line(p + "_new", list(new.values())); D[p].update(new)
print(f"\n{P[-1]}, everything that was touched or failed:")
for k, q in D[P[-1]].items():
    if q["hits"] or q["rack_touch"] or not q["ok"]: print(k, "A", q["slot_a"], "B", q.get("slot_b"), "mu %.2f" % q.get("mu", 0), "ok" if q["ok"] else "FAIL", q["why"][:110], "| hits", q["hits"][:4], "| rack", q["rack_touch"][:4])
