import sys,numpy as np,json
P=sys.argv[1]; i=int(sys.argv[2]); st=int(sys.argv[3]) if len(sys.argv)>3 else 10
R={q["idx"]:q for q in json.load(open(P+".json"))}; q=R[i]
a=np.load(f"{P}_trials/p_{i}.npy"); a=a[a[:,1]>=4]; t0=a[a[:,1]==6][0,0]; print(P,i,"slot",q["slot_a"],"mu %.2f"%q["mu"],q["why"][:50],q["hits"],q["rack_touch"],"max tau",round(q["max_arm_tau"],1),"min grip",round(q["min_grip_n"],1))
for r in a[::st]: print(f" {r[0]-t0:+.2f} ph{int(r[1])} | pel {100*r[8]:5.1f} {100*(r[9]-q['y_aim']):+5.1f} yaw {57.3*r[10]:+5.1f} | tote y {100*(r[12]-q['y_aim']):+5.1f} z {r[13]:.3f} yaw {57.3*r[14]:+5.1f} roll {57.3*r[15]:+5.1f} | gap {1000*r[2:8].min():.0f}")
