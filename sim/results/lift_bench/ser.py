import json,sys,numpy as np
tt=np.arange(0,6.01,.5)
for P in sys.argv[1:]:
    Y=[];D=[]
    for q in json.load(open(P+".json")):
        a=np.load(f"{P}_trials/p_{q['idx']}.npy")
        if not (a[:,1]==6).any(): continue
        t=a[:,0]-a[a[:,1]==6][0,0]; i=[int(np.argmin(abs(t-u))) for u in tt]; Y.append(100*abs(a[i,12]-q["y_aim"])); D.append(100*a[i,8])
    Y,D=np.array(Y),np.array(D); print(P,len(Y),"\n t   ",list(tt),"\n |y| median",list(np.median(Y,0).round(1)),"\n |y| p90   ",list(np.quantile(Y,.9,axis=0).round(1)),"\n pelvis x median",list(np.median(D,0).round(1)),"\n pelvis x max   ",list(D.max(0).round(1)))
