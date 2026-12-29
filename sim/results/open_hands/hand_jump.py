"""hand_jump.py OUT...   how far the hands spring out and drop in the first 0.3 s after the squeeze, and how far they drag the tote"""
import sys,os,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from clearance_stats import *
for o in sys.argv[1:]:
    R=load(o); O=[];D=[];J=[];E=[];B=[];SW=[]
    for i,(q,a) in R.items():
        k=np.where(a[:,1]==2)[0]; r=np.where(a[:,1]==3)[0]; ty=a[-1,24]
        if len(k)<20: continue
        L=1000*np.abs(a[:,6]-ty); Rr=1000*np.abs(a[:,15]-ty)
        J.append(max((L[k[:15]]-L[k[0]-1]).max(),(Rr[k[:15]]-Rr[k[0]-1]).max())); D.append(1000*max(a[k[0]-1,7]-a[k[:15],7].min(),a[k[0]-1,16]-a[k[:15],16].min()))
        r=r[:150]; O.append([L[r].mean(),L[r].std(),Rr[r].mean(),Rr[r].std()]); SW.append(1000*a[r,21].std()); B.append([1000*a[r,4].min(),1000*a[r,13].min()])
        tt=1000*(a[-1,23:25]-a[k[0]-1,23:25]); E.append(np.hypot(*tt))
    O=np.array(O);B=np.array(B)
    print(o.split('/')[-1],'hand jumps out in first 0.3 s of open: median %.0f p95 %.0f max %.0f mm; drops: median %.0f p95 %.0f'%(np.median(J),np.percentile(J,95),max(J),np.median(D),np.percentile(D,95)),'| retract: L off tote middle %.0f sd %.1f, R %.0f sd %.1f (body sway sd %.0f), least to own tote %.0f/%.0f'%(*O.mean(0),np.mean(SW),B[:,0].min(),B[:,1].min()),'| tote pushed after release: median %.1f max %.1f mm'%(np.median(E),max(E)))
