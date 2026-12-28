import sys,glob,numpy as np,json
for out in sys.argv[1:]:
    P={}
    for f in glob.glob(out+'_trials/h_*.npz'):
        z=np.load(f); a,n=z['a'],z['n']
        for k,q in enumerate(n):
            b=a[a[:,1]==k]
            P.setdefault(str(q),[]).append([b[-1,0]-b[0,0]+.1,*b[-8:,2:7].mean(0)])
    print(out.split('/')[-1]); print(f"{'phase':14s}{'n':>4s}{'dur':>7s} {'tote pitch':>16s} {'grip x mm':>15s} {'grip z mm':>14s} {'hands pitch':>14s} {'body pitch':>14s}   (end of phase, nose up +, grip relative to tote centre)")
    for q,v in P.items():
        v=np.array(v); print(f"{q:14s}{len(v):4d}{v[:,0].mean():7.1f} "+' '.join(f"{v[:,k].mean():+8.1f}+-{v[:,k].std():4.1f}" for k in range(1,6)))
    J=[r for r in json.load(open(out+'.json')) if r.get('err_aim')]; e=1000*np.array([r['err_aim'] for r in J]); m=100*np.array([r['max_in_b'] for r in J])
    print(f"placed {len(J)}  x {e[:,0].mean():+.1f}+-{e[:,0].std():.1f}  y {e[:,1].mean():+.1f}+-{e[:,1].std():.1f}  max|x| {abs(e[:,0]).max():.0f}  within 3cm {(abs(e).max(1)<30).sum()} 2cm {(abs(e).max(1)<20).sum()}  deepest {m.max():.1f} med {np.median(m):.1f}")
