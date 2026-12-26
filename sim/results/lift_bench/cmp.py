"""One line per run set: cmp.py [--only lo hi] RUN...  (mm / cm; tote_y relative to where the tote stood)"""
import sys, json, numpy as np
a=sys.argv[1:]; lo,hi=0,10**9
if a[0]=="--only": lo,hi=int(a[1]),int(a[2]); a=a[3:]
print(f"{'run':14s}  n | hit(max N) rack drop/other | on board s | pel_y,vy leaving | |tote_y| max: med p90 max | >6cm >10cm | min hand gap: min <10mm | pel_x max lift | lean max | slip mm | sway back_out | tote_z min after off")
for P in a:
    R=[q for q in json.load(open(P+".json")) if lo<=q["idx"]<=hi]; o=[]
    for q in R:
        b=np.load(f"{P}_trials/p_{q['idx']}.npy"); l=b[b[:,1]==6]; bo=b[b[:,1]==7]; ya=q["y_aim"]
        if not len(l): continue
        on=np.where(l[:,13]<0.963)[0]; k=on[-1] if len(on) else 0; t=l[:,0]-l[0,0]; vy=np.gradient(l[:,9],l[:,0])
        al=np.vstack([l,bo]); aft=al[k+1:]
        o.append((t[k],100*(l[k,9]-ya),100*vy[max(0,k-3):k+3].mean(),100*np.abs(al[:,12]-ya).max(),1000*min(al[:,2:8].min(),9),1000*al[:,[2,3,6,7]].min(),100*l[:,8].max(),100*(bo[:,12].max()-bo[:,12].min())/2 if len(bo) else np.nan,aft[:,13].min() if len(aft) else 0))
    o=np.array(o); h=[x for q in R for x in q["hits"]]
    oth=[(q["idx"],q["why"][:40]) for q in R if "turn_a" not in q["why"] and not q["hits"]]
    slip=[q.get("slip_mm",q.get("slip",np.nan)) or np.nan for q in R]
    print(f"{P:14s} {len(R):2d} | {sum(bool(q['hits']) for q in R):2d} ({max([x[5] for x in h],default=0):3.0f}) {sum(bool(q['rack_touch']) for q in R)} {oth[:3]} | {np.median(o[:,0]):.2f} {o[:,0].max():.2f} | {np.abs(o[:,1]).mean():.1f} {np.abs(o[:,2]).mean():4.1f} | {np.median(o[:,3]):4.1f} {np.percentile(o[:,3],90):4.1f} {o[:,3].max():4.1f} | {(o[:,3]>6).sum()} {(o[:,3]>10).sum()} | {o[:,5].min():3.0f} {(o[:,5]<10).sum()} | {o[:,6].mean():.1f} {o[:,6].max():.1f} | {np.nanmedian(o[:,7]):.1f} {np.nanmax(o[:,7]):.1f} | {o[:,8].min():.3f}")
