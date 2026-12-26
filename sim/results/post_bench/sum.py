import sys,json,re,numpy as np
C="t ph hand_post hand_nb elbow_post elbow_nb tote_post tote_nb pel_x pel_y pel_yaw pel_roll tote_x tote_y tote_z tote_roll tote_pitch tote_yaw outer_y tip_y hand_tilt_x hand_tilt_z hand_x".split(); c={n:i for i,n in enumerate(C)}
only=None
if "--only" in sys.argv: k=sys.argv.index("--only"); only=set(map(int,open(sys.argv[k+1]).read().split())); del sys.argv[k:k+2]
print("run            n  ok | post touched (maxN) nb pierced(max mm) arm/body | clear p10/med adv: post nb | low: post nb | after: post nb | swing low cm | lunge>6 >10 deepest | err-aim x y (3cm) | adv s")
for P in sys.argv[1:]:
    R=[q for q in json.load(open(P+".json")) if only is None or q["idx"] in only]
    o=[];tch=0;F=0;prc=0;pm=0;L=[];dp=[];E=[];T=[];sw=[];body=0
    for q in R:
        if q.get("err_b") is None: continue
        s=int(q["slot_b"]); sg=-1 if s==0 else 1
        a=np.load(f"{P}_trials/p_{q['idx']}.npy"); txt=open(f"{P}_trials/trial_{q['idx']:02d}.log").read()
        g=re.findall(r"-> y_b ([+-][\d.]+)",txt) or re.findall(r"\(y_b=([+-][\d.]+)",txt); aim=float(g[0]) if len(g[0])>5 else {0:-.865,3:.865,1:-.3,2:.3}[s]
        h=[x for x in q["rack_touch"] if "post" in x[2]]; tch+=bool(h); F=max([F]+[x[5] for x in h]); body+=any(k in x[1] for x in q["rack_touch"] for k in("elbow","torso","shoulder","pelvis"))
        m=min([a[:,k].min() for k in ((3,5,7) if s in (0,3) else (2,3,4,5,6,7))])*1000; prc+=m<0; pm=min(pm,m)
        f=lambda ks,n:1000*a[np.isin(a[:,1],ks),c[n]].min()
        o.append([f((1,),"hand_post"),f((1,),"hand_nb"),f((2,),"hand_post"),f((2,),"hand_nb"),f((3,4,5,6),"hand_post"),f((3,4,5,6),"hand_nb")])
        lo=a[a[:,1]==2]; sw.append(100*np.abs(lo[:,13]-sg*aim).max())
        b=np.load(f"{P}_trials/trial_{q['idx']:02d}_set_down.npy"); x=100*b[b[:,1]<=3,2]; L.append((x-np.minimum.accumulate(x)).max()); dp.append(x.max())
        E.append((1000*q["err_b"][0],1000*(q["err_b"][1]+{0:-.9,3:.9,1:-.3,2:.3}[s]-aim)*sg)); ad=a[a[:,1]==1]; T.append(ad[-1,0]-ad[0,0])
    o=np.array(o);E=np.array(E);L=np.array(L); p=lambda j:f"{np.percentile(o[:,j],10):4.0f}/{np.median(o[:,j]):3.0f}"
    print(f"{P.split('/')[-1]:12s} {len(R):3d} {sum(q['ok'] for q in R):3d} | {tch:2d} ({F:.0f})  {prc:2d} ({pm:.0f})  {body:2d} | {p(0)} {p(1)} | {p(2)} {p(3)} | {p(4)} {p(5)} | {np.mean(sw):.1f} max {max(sw):.1f} | {(L>6).sum()} {(L>10).sum()} {max(dp):.1f} | {E[:,0].mean():+.0f}±{E[:,0].std():.0f} {E[:,1].mean():+.0f}±{E[:,1].std():.0f} ({(np.abs(E).max(1)<30).sum()}) | {np.mean(T):.1f}")
