import sys,json,numpy as np
from sdP import row
for P in sys.argv[1:]:
    Q=json.load(open(P+".json")); pl=[q for q in Q if q.get("err_b") is not None]; g=lambda k,s=pl:np.array([q[k] for q in s if q.get(k) is not None],float)
    r=[row(np.load(f"{P}_trials/trial_{q['idx']:02d}_set_down.npy"),q) for q in pl]; h=lambda k:np.array([v[k] for v in r],float); s=np.array([[abs(v) for v in q["slip"][:3]] for q in pl])*1000
    print(f"{P:3s} ok {sum(q['ok'] for q in Q)}/{len(Q)} | true pitch at touch {h('pitch_t').mean():+.1f}±{h('pitch_t').std():.1f} [{h('pitch_t').min():+.0f}..{h('pitch_t').max():+.0f}] | rack clearance going in {1000*g('min_rack_clear_b').mean():.0f} min {1000*g('min_rack_clear_b').min():.0f} mm | dropped from {1000*g('z_at_release').mean():.0f} max {1000*g('z_at_release').max():.0f} mm | load at release {g('load_at_release').mean():.2f} | slip x y z max {s.max(0).round(0)} mm, median {np.median(s,0).round(1)} | min grip {g('min_grip_n').min():.0f} N | arm torque max {g('max_arm_tau').max():.0f}, saturated {g('tau_sat_s').max():.1f} s | tilt at the end {g('tilt').max():.1f}")
    for q in Q:
        if not q["ok"]: print("     FAIL",q["idx"],"A",q["slot_a"],"B",q.get("slot_b"),"mu %.2f"%q.get("mu",0),q["why"][:120])
