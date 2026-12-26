import sys,json,numpy as np
for P in sys.argv[1:]:
    o=[]
    for q in json.load(open(P+".json")):
        a=np.load(f"{P}_trials/p_{q['idx']}.npy"); l=a[a[:,1]>=6];
        if not len(l): continue
        o.append((100*l[:,8].max(),q["idx"],round(100*np.abs(l[:,12]-q["y_aim"]).max(),1),[(x[1][:18],x[2],x[5]) for x in q["rack_touch"]][:2]))
    o.sort(reverse=True); v=[x[0] for x in o]; print(P,"pel_x max: mean %.1f sd %.1f  >35: %d >38: %d |"%(np.mean(v),np.std(v),sum(x>35 for x in v),sum(x>38 for x in v)),[(round(float(x[0]),1),)+x[1:] for x in o[:5]])
