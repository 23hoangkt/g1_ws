import sys,json,numpy as np
for P in sys.argv[1:]:
    R=json.load(open(P+".json")); A=[(q,np.load(f"{P}_trials/p_{q['idx']}.npy")) for q in R]; out=[]
    for k,n in ((1,"adv"),(2,"ins"),(3,"cls"),(4,"touch"),(6,"lift"),(7,"back")):
        g=np.array([1000*a[a[:,1]==k][:,2:8].min() if (a[:,1]==k).any() else 300 for _,a in A]); out.append(f"{n} {g.min():.0f} (<20mm: {(g<20).sum()})")
    mv=[1000*np.abs(a[a[:,1]<=3][:,12]-q["y_aim"]).max() for q,a in A]
    print(P,len(R),"min gap to neighbour totes [mm]:",", ".join(out),"| picked tote moved before the touch: max %.1f mm"%max(mv))
