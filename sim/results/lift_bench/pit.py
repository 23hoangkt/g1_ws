import sys,json,numpy as np
for P in sys.argv[1:]:
    R=[q for q in json.load(open(P+".json")) if q.get("err_b") is not None]; M=[]
    for q in R:
        a=np.load(f"{P}_trials/f_{q['idx']}.npy"); b=a[a[:,1]==q["phases"].index("place_low")]; T=b[-1,0]
        M.append([[*b[np.argmin(abs(b[:,0]-(T+u)))][[5,4,12,11]]] for u in (-3.6,-3,-2.4,-1.8,-1.2,-.8,-.4,-.2,0)])
    M=np.array(M); print(P,"n",len(M),"| s before touch: true pitch / robot believes / slip / biggest arm torque")
    for i,u in enumerate((-3.6,-3,-2.4,-1.8,-1.2,-.8,-.4,-.2,0)): print(f"   {u:+.1f}: true {M[:,i,0].mean():5.1f}±{M[:,i,0].std():.1f}  believes {(M[:,i,0]-M[:,i,1]).mean():5.1f}±{(M[:,i,0]-M[:,i,1]).std():.1f}  slip {M[:,i,1].mean():+5.1f}±{M[:,i,1].std():.1f}  tau {M[:,i,2].mean():.1f}")
