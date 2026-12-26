import sys,json,numpy as np
from collections import OrderedDict
for P in sys.argv[1:]:
    R=[q for q in json.load(open(P+".json")) if q.get("err_b") is not None]; ph=["lift","back_out","carry_pose","turn_a","leave_a","travel","look_b","place_dock","place_raise","place_adv","place_low","lay_flat"]
    S={p:[] for p in ph}
    for q in R:
        a=np.load(f"{P}_trials/f_{q['idx']}.npy")
        for p in ph:
            if p in q["phases"]:
                b=a[a[:,1]==q["phases"].index(p)]
                if len(b): S[p].append((b[-1,4],b[-1,2],b[-1,5]))
    m=np.array([100*q["max_in_b"] for q in R]); t=[any("torso" in h[1] for h in q["rack_touch"]) for q in R]
    print(f"{P}: placed {len(R)} ok {sum(q['ok'] for q in R)} | chest on beam {sum(t)} | deepest body mean {m.mean():.1f} max {m.max():.1f} >40: {(m>40).sum()} | neighbour tote A {sum(any(h[0] in ('lift','pick_ins','pick_cls') for h in q['hits']) for q in R)} B {sum(any(h[2].startswith('b_tote') for h in q['hits']) for q in R)}")
    print("   pitch slip at the end of each phase:",{p:f"{np.mean([v[0] for v in S[p]]):+.1f}±{np.std([v[0] for v in S[p]]):.1f}" for p in ph if S[p]})
