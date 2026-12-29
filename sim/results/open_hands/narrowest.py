"""narrowest.py OUT N   the N narrowest moments: which hand, when, and what it was doing"""
import sys,os,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from clearance_stats import *
R=load(sys.argv[1]); X=[]
for i,(q,a) in R.items():
    l,r=outer(q,a); k0=np.where(a[:,1]==2)[0][0]; w=np.minimum(l,r).copy(); w[:k0]=9
    k=int(w.argmin()); h=0 if l[k]<r[k] else 1; b=a[k]; c=2+9*h; ty=a[-1,24]
    X.append((1000*w[k],i,q['slot_b'],'LR'[h],PH[int(b[1])],b[0]-a[k0,0],1000*b[c+2],1000*(abs(b[c+4]-ty)-.2),1000*(.5*(b[6]+b[15])-ty),b[c+3]-b[23],b[c+5]-b[25],np.degrees(np.arctan2(b[c+6],-b[c+7] if h==0 else b[c+7])),np.degrees(np.arcsin(b[c+8])),1000*(b[21]-a[k0,21]),np.degrees(b[22]),1000*q['gaps_b'][1-h if q else 0],q['gaps_b']))
X.sort()
for x in X[:int(sys.argv[2])]: print('clear %3.0f #%d slot %d hand %s %s t%+.2f | own %3.0f pad off tote %3.0f pair shift %+3.0f | dx %+.2f dz %+.2f yaw %+3.0f roll %+3.0f | body moved y %+3.0f yaw %+.1f | free %3.0f'%x[:16],np.round(1000*np.array(x[16])))
