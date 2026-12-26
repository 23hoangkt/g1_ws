"""Which trial numbers put the tote in a slot next to an upright?  Replays only the clutter draw of run_mission."""
import sys, json, os
sys.path.insert(0,'/home/kt/humanoid/slam_ws/sim'); os.environ["MUJOCO_GL"]="egl"
import numpy as np, mujoco, arms_mission as am
from station import StationScene
import layout as L
env=am.make_env("multiroom"); m=env.m
A,B=StationScene(m,""),StationScene(m,"b_")
rng0=np.random.default_rng(42); out={}
for i in range(1400):
    slot_a=int(rng0.integers(1,3)); rng0.uniform(-0.03,0.03); [rng0.uniform() for _ in range(3)]
    rng=np.random.default_rng(100+i)
    A.apply("clutter",rng,fill=0.5,recess=(0.0,0.04),force_off=[(1,slot_a)])
    pl=B.apply("clutter",rng,fill=0.5,recess=(0.0,0.04))
    occ={}
    for s in range(4):
        g=B.totes[(1,s)]
        on=any(q[0]==1 and q[1]==s for q in pl)
        occ[s]=(on,round(float(m.geom_pos[g][1]),4),round(float(m.geom_pos[g][0]),4))
    free=[s for s in range(4) if not occ[s][0]]
    slot=min(free,key=lambda k:abs(L.SLOT_Y[k])) if free else None
    out[i]=dict(slot=slot,occ={s:o[1:] for s,o in occ.items() if o[0]})
json.dump(out,open(sys.argv[1],"w"))
from collections import Counter
print(Counter(v["slot"] for v in out.values()))
for f in ("arms_ride_multiroom","arms_ride"):
    r=json.load(open(f"/home/kt/humanoid/slam_ws/sim/results/{f}.json"))
    print(f,"mismatch:",[(x["idx"],x.get("slot_b"),out[x["idx"]]["slot"]) for x in r if x.get("slot_b")!=out[x["idx"]]["slot"]])
