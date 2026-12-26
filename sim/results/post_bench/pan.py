import sys,json,numpy as np
PH=("pick_raise","pick_adv","pick_ins","pick_cls","touch","grasp","lift","back_out")
for P in sys.argv[1:]:
    R=json.load(open(P+".json")); A={q["idx"]:np.load(f"{P}_trials/p_{q['idx']}.npy") for q in R}
    print(f"== {P}: n={len(R)}  hit a shelf tote: {sum(bool(q['hits']) for q in R)} (max {max([h[5] for q in R for h in q['hits']],default=0)} N)  rack: {sum(bool(q['rack_touch']) for q in R)}  other ends: {[(q['idx'],q['why'][:50]) for q in R if 'stop' not in q['why'] and 'turn_a' not in q['why'] and not q['hits']][:5]}")
    for k,ph in enumerate(PH):
        o=[];
        for i,q in ((q["idx"],q) for q in R):
            a=A[i]; b=a[a[:,1]==k]
            if len(b): o.append([1000*b[:,2].min(),1000*b[:,3].min(),1000*min(b[:,4].min(),b[:,5].min()),1000*min(b[:,6].min(),b[:,7].min()),100*(b[-1,9]-q["y_aim"]),100*(b[:,12].min()-q["y_aim"]),100*(b[:,12].max()-q["y_aim"]),57.3*b[-1,10],57.3*b[-1,14],100*b[-1,8]])
        o=np.array(o); print(f"  {ph:10s} left hand {np.median(o[:,0]):4.0f}/{o[:,0].min():4.0f}  right hand {np.median(o[:,1]):4.0f}/{o[:,1].min():4.0f}  elbows {o[:,2].min():4.0f}  tote {o[:,3].min():4.0f} mm | pel_y end {o[:,4].mean():+.1f}±{o[:,4].std():.1f}  tote_y min {o[:,5].mean():+.1f}±{o[:,5].std():.1f} max {o[:,6].mean():+.1f}±{o[:,6].std():.1f} cm | yaw end {o[:,7].mean():+.1f}  tote yaw {o[:,8].mean():+.1f} | pel_x {o[:,9].mean():.1f}")
