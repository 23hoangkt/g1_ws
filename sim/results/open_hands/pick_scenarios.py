"""(from sim/)  pick_scenarios.py FROM TO   scenario numbers in which the robot must place next to an upright (first line) or not (second line)"""
import sys,os; sys.path.insert(0,os.getcwd())
import numpy as np, arms_mission as A
from station import StationScene
env=A.make_env("multiroom"); m=env.m; E=[];I=[]
sys.argv[1:]=[int(v) for v in sys.argv[1:]]
for i in range(sys.argv[1],sys.argv[2]):
    rng=np.random.default_rng(42)
    for j in range(i+1): sa=int(rng.integers(1,3)); rng.uniform(-0.03,0.03); [rng.uniform(-1,1) for _ in range(3)]
    r=np.random.default_rng(100+i); StationScene(m,"").apply("clutter",r,fill=0.5,recess=(0.0,0.04),force_off=[(1,sa)]); p=StationScene(m,"b_").apply("clutter",r,fill=0.5,recess=(0.0,0.04))
    o={int(q[1]) for q in p if q[0]==1}
    if len(o)==4: continue
    (E if {1,2}<=o else I).append(i)
print(*E); print(*I)
