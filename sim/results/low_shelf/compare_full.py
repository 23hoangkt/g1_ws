"""Full missions with the shelf at 0.86 m (arms_slot0) and at 0.70 m (low_shelf), on the scenarios both have run, and the ones only the new batch has: compare_full.py [OLD NEW]
`clean`: the mission succeeded and nothing of the robot or the tote touched a rack, a tote on it, a wall, a machine or somebody."""
import json, sys, numpy as np
from pathlib import Path
R = Path(__file__).resolve().parent.parent          # results/
F = {"": "two floors", "_multiroom": "multi-room", "_edge": "multi-room, beside an upright", "_new": "multi-room 83-94", "_unseen": "multi-room, beside an upright, never used"}
OLD, NEW = sys.argv[1:3] if len(sys.argv) > 2 else ("arms_slot0", "low_shelf")
name = lambda p, f: R / p / ((f[1:] or "multistory") + ".json") if (R / p).is_dir() else R / f"{p}{f}.json"
load = lambda p: {(f, q["idx"]): q for f in F if name(p, f).exists() for q in json.load(open(name(p, f)))}
at_b = lambda q, w: [h for h in q["hits"] + q["rack_touch"] if h[2].startswith("b_") and w in h[2]]
clean = lambda q: q["ok"] and not q["hits"] and not q["rack_touch"]
def line(n, Q):
    pl = [q for q in Q if q.get("err_aim") is not None]
    if not pl: return print(f"{n:44s} {len(Q)} runs, nothing placed")
    E = np.array([q["err_aim"][:2] for q in pl]) * 1000; s = {k: [q for q in pl if q["slot_b"] == k] for k in (0, 3)}; inner = [q for q in pl if q["slot_b"] in (1, 2)]
    t = lambda q: at_b(q, "tote_1_") or at_b(q, "post")
    print(f"{n:44s} done {sum(q['ok'] for q in Q)}/{len(Q)}, clean {sum(map(clean, Q))} | touched next tote or upright at B: slot 0 {sum(bool(t(q)) for q in s[0])}/{len(s[0])}, slot 3 {sum(bool(t(q)) for q in s[3])}/{len(s[3])}, inner {sum(bool(t(q)) for q in inner)}/{len(inner)}"
          f" | aim x {E[:,0].mean():+.0f}±{E[:,0].std():.0f} y {E[:,1].mean():+.0f}±{E[:,1].std():.0f} max {np.abs(E).max():.0f}, 3 cm {(np.abs(E).max(1) <= 30).sum()}/{len(E)}, 2 cm {(np.abs(E).max(1) <= 20).sum()} | deepest {100*max(q['max_in_b'] for q in pl if q.get('max_in_b')):.1f} cm"
          f" | dropped {sum('drop' in q['why'] for q in Q)}, fell {sum('fell' in q['why'] for q in Q)} | retries {sum(q['tries'] > 1 for q in Q)} | {np.median([q['t_total'] for q in pl]):.0f} s")
a, b = load(OLD), load(NEW); both = [k for k in b if k in a]
line("before, same scenarios", [a[k] for k in both]); line("after,  same scenarios", [b[k] for k in both])
print("clean before -> after: got better", [k[0] + "#" + str(k[1]) for k in both if clean(b[k]) and not clean(a[k])], " got worse", [k[0] + "#" + str(k[1]) for k in both if clean(a[k]) and not clean(b[k])])
for f, n in F.items():
    k = [k for k in b if k[0] == f]
    if k: line("after:  " + n, [b[i] for i in k])
line("after, all", list(b.values()))
print("\neverything that was touched or failed after:")
for k, q in b.items():
    if not clean(q): print("  ", F[k[0]], "#%d" % k[1], "A", q["slot_a"], "B", q.get("slot_b"), "mu %.2f" % (q.get("mu") or 0), "ok" if q["ok"] else "FAIL", q["why"][:90], "| hits", q["hits"][:4], "| rack", q["rack_touch"][:4])
