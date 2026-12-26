"""Set-down at Rack B, pair by pair, from the full batches' per-tick logs."""
import json,sys,numpy as np
from pathlib import Path
R=Path("/home/kt/humanoid/slam_ws/sim/results")
def rd(p):
    o={}
    for f in ("","_multiroom","_edge"):
        for q in json.load(open(R/f"{p}{f}.json")):
            if q.get("err_b") is None: continue
            a=np.load(R/f"{p}{f}_trials"/f"trial_{q['idx']:02d}_set_down.npy"); t=a[:,0]; ph=a[:,1]
            low=a[ph==0]; lay=a[ph==1]; rel=a[ph==2]; op=a[ph==3]; land=low[-1] if len(low) else a[0]
            x=a[:,2]; i=int(x.argmax())
            w=low[(low[:,0]>low[-1,0]-1.0)]
            o[(f,q["idx"])]=dict(x0=100*low[0,2],v0=100*(low[25,2]-low[0,2])/.5,xtouch=100*land[2],vtouch=100*(land[2]-low[-10,2])/.18,t_low=low[-1,0]-low[0,0],t_lay=len(lay)*.02,xmax=100*x.max(),tmax=t[i]-low[-1,0],phmax=ph[i],
              gain_low=100*(land[2]-low[0,2]),gain_after=100*(x.max()-land[2]),pitch0=low[0,18],pitch_t=land[18],roll_t=land[19],lean_t=np.degrees(land[10]) if abs(land[10])<1 else land[10],corner=1000*land[20],ff=land[9],cmd_t=land[8],reach_t=100*(land[12]-land[2]) if land.size>12 else 0,fx=land[15],fz=land[17],
              tz=100*low[0,7],tote_rel=100*(low[0,5]-low[0,2]),torso=any("torso" in h[1] for h in q["rack_touch"]))
    return o
if __name__=="__main__":
    A,B=rd("arms_post"),rd("arms_lift"); K=[k for k in A if k in B]; hit=[k for k in K if B[k]["torso"]]
    for v in A[K[0]]:
        a,b,h=(np.array([D[k][v] for k in S],float) for D,S in ((A,K),(B,K),(B,hit))); d=b-a
        print(f"{v:10s} before {a.mean():+7.2f}±{a.std():5.2f} after {b.mean():+7.2f}±{b.std():5.2f} diff {d.mean():+6.2f} (t {d.mean()/max(1e-9,d.std()/len(d)**.5):+5.1f}) | {len(hit)} hits {h.mean():+7.2f}±{h.std():5.2f}")
    for k in hit: print(k,{v:round(float(B[k][v]),2) for v in ("x0","v0","xtouch","vtouch","t_low","t_lay","xmax","tmax","phmax","pitch0","pitch_t","roll_t","corner","ff","reach_t","tz")})
