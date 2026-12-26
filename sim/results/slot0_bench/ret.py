"""The body and the hands from letting go to the way out: ret.py RUN...   Course of body y, yaw (true, rack frame; mean and spread over the runs) and what goes with a small clearance."""
import sys,json,os,numpy as np
np.set_printoptions(suppress=True,precision=1,linewidth=220)
T=np.arange(0,4.6,0.4)
for P in sys.argv[1:]:
    Y=[];W=[];X=[];C=[];I=[];A=[]
    for q in json.load(open(P+".json")):
        f=f"{P}_trials/p_{q['idx']}.npy"
        if not os.path.exists(f) or not q.get("gaps_b"): continue
        a=np.load(f); r=np.nonzero(a[:,1]>=4)[0][0]; b=a[r:]; t=b[:,0]-b[0,0]; y0=b[0,9]; g=lambda v:np.interp(T,t,v,right=np.nan)
        # columns: hand_post 2, hand_nb 3, pel_x 8, pel_y 9, pel_yaw 10
        Y.append(g(1000*(b[:,9]-y0))); W.append(g(np.degrees(b[:,10]))); X.append(g(100*b[:,8]))
        s=b[:,1]>=5; k=np.argmin(np.minimum(b[s,2],b[s,3])); m=b[s][k]; C.append((min(m[2],m[3]),q["idx"],q["slot_b"],m[2]<m[3],m[0]-b[0,0],np.degrees(m[10]),1000*(m[9]-y0),1000*q["err_aim"][1],m[1],100*m[8]))
    Y,W,X=map(np.array,(Y,W,X)); print(f"{P}: s after letting go {T}\n   body y [mm]  mean {np.nanmean(Y,0)}\n                sd   {np.nanstd(Y,0)}\n   body yaw deg mean {np.nanmean(W,0)}\n                sd   {np.nanstd(W,0)}\n   body x [cm]  mean {np.nanmean(X,0)}")
    C=sorted(C); print("   closest: clearance [mm], run, slot, to the upright?, s after letting go, body yaw, body moved sideways mm, tote off the aim y, phase, body x")
    for c in C[:6]: print("     %4.0f  #%d slot %d %s %.1f s yaw %+.1f y %+.0f aim %+.0f ph %d x %.0f"%(c[0],c[1],c[2],"upright" if c[3] else "next   ",*c[4:]))
    C=np.array([[float(v) for v in c] for c in C]); up=C[C[:,3]==1]; 
