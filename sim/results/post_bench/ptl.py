import sys,json,numpy as np
P=sys.argv[1]; R=json.load(open(P+".json")); A={q["idx"]:np.load(f"{P}_trials/p_{q['idx']}.npy") for q in R}
for k,n,T,dt in ((3,"pick_cls",3,.5),(4,"touch",1,.2),(5,"grasp",.6,.1),(6,"lift",4.4,.2),(7,"back_out",7,1.0)):
    print(n,"t | n | pel_x | pel_y-aim | yaw | tote_y-aim | tote z | tote yaw | tote roll | L tip y, R tip y - tote_y")
    for t in np.arange(0,T,dt):
        v=[]
        for q in R:
            a=A[q["idx"]]; a=a[a[:,1]==k]; b=a[(a[:,0]-a[0,0]>=t-1e-3)&(a[:,0]-a[0,0]<t+dt-1e-3)] if len(a) else a
            if len(b): v.append([100*b[:,8].mean(),100*(b[:,9].mean()-q["y_aim"]),57.3*b[:,10].mean(),100*(b[:,12].mean()-q["y_aim"]),b[:,13].mean(),57.3*b[:,14].mean(),57.3*b[:,15].mean(),1000*min(b[:,2].min(),b[:,3].min())])
        if len(v)>3:
            v=np.array(v); m,s=v.mean(0),v.std(0); print(f"  {t:.1f} {len(v):2d} | {m[0]:5.1f}±{s[0]:.1f} | {m[1]:+5.1f}±{s[1]:.1f} | {m[2]:+5.1f}±{s[2]:.1f} | {m[3]:+5.1f}±{s[3]:.1f} | {m[4]:.3f} | {m[5]:+5.1f} | {m[6]:+5.1f} | min hand gap {v[:,7].min():.0f}")
