"""Where does the sideways error of the standing tote come from?  Off the aimed line [mm]: at the touch, when the hands let go, at the end; and the localization (tag) error: yerr.py RUN..."""
import sys,json,os,numpy as np
for P in sys.argv[1:]:
    V=[]
    for q in json.load(open(P+".json")):
        f=f"{P}_trials/trial_{q['idx']:02d}_set_down.npy"
        if not os.path.exists(f) or not q.get("err_aim"): continue
        b=np.load(f); k1=np.nonzero(b[:,1]>=1)[0][0]; k2=np.nonzero(b[:,1]>=2)[0][0]; k3=np.nonzero(b[:,1]>=3)[0]; k3=k3[0] if len(k3) else -1
        end=b[-1,6]; aim=end-q["err_aim"][1]; per=32
        V.append([1000*(v-aim) for v in (b[max(0,k1-per):k1,6].mean(),b[k1,6],b[k2,6],b[k3,6],end)]+[1000*(end-b[k1,6]),q["mu"]])
    V=np.array(V); m,s=V.mean(0),V.std(0); r=lambda i,j:np.corrcoef(V[:,i],V[:,j])[0,1]
    print(f"{P:4s} n {len(V)} | mean over the last gait period {m[0]:+.1f}±{s[0]:.1f}, at the touch {m[1]:+.1f}±{s[1]:.1f}, letting go {m[2]:+.1f}±{s[2]:.1f}, squeeze gone {m[3]:+.1f}±{s[3]:.1f}, end {m[4]:+.1f}±{s[4]:.1f} | moved after the touch {m[5]:+.1f}±{s[5]:.1f} (max {np.abs(V[:,5]).max():.0f}), r with mu {np.corrcoef(np.abs(V[:,5]),V[:,6])[0,1]:+.2f}")
