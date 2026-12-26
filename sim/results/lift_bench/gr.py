import sys,json,numpy as np
for P in sys.argv[1:]:
    o=[]
    for q in json.load(open(P+".json")):
        a=np.load(f"{P}_trials/p_{q['idx']}.npy"); f=lambda k:a[a[:,1]==k]; c,t,g,l=f(3),f(4),f(5),a[a[:,1]>=6]
        if not len(t) or not len(l): continue
        o.append((q["idx"],c[-1,0]-c[0,0],t[-1,0]-t[0,0],100*(c[-1,9]-q["y_aim"]),57.3*c[-1,10],100*(l[0,9]-q["y_aim"]),57.3*l[0,10],100*np.abs(l[:,12]-q["y_aim"]).max()))
    o=np.array(o); print(f"{P}: cls {o[:,1].mean():.2f}s touch {o[:,2].mean():.2f}s (max {o[:,2].max():.2f}) | end cls pel_y {o[:,3].mean():+.1f}±{o[:,3].std():.1f} yaw {o[:,4].mean():+.1f}±{o[:,4].std():.1f} | start lift pel_y {o[:,5].mean():+.1f}±{o[:,5].std():.1f} yaw {o[:,6].mean():+.1f}±{o[:,6].std():.1f}")
    print("   worst:",[(int(v[0]),)+tuple(np.round(v[1:],1)) for v in o[np.argsort(-o[:,7])][:6]])
