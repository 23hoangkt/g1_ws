"""clearance_stats.py OUT...   least distance of a hand to the next tote or the upright, by phase, from the records of hand_clearance.py"""
import numpy as np,glob,sys,json
PH=("lay","rel","open","retr")
# cols: 0 t 1 ph | hand q: 2+9q: nearTote nearPost nearOwn padx pady padz nx ny nz | 20 bx by byaw tx ty tz
def load(o):
    J={q['idx']:q for q in json.load(open(o+'.json'))}; R={}
    for i,q in J.items():
        try: a=np.load(f'{o}_trials/k_{i}.npy')
        except Exception: continue
        if len(a): R[i]=(q,a)
    return R
def outer(q,a):
    """clearance of the outer thing for each hand, only while the hand is beside something (< 0.4)"""
    return np.minimum(a[:,2],a[:,3]),np.minimum(a[:,11],a[:,12])
if __name__=="__main__":
    for o in sys.argv[1:]:
        R=load(o); M=[]
        for i,(q,a) in R.items():
            l,r=outer(q,a); row=[i,q['slot_b']]
            for p in range(4):
                k=a[:,1]==p
                row+=[1000*l[k].min() if k.any() else 400,1000*r[k].min() if k.any() else 400]
            M.append(row)
        M=np.array(M,float); mn=M[:,2:].min(1)
        print(o.split('/')[-1],len(M),'touched',sum(bool(q['rack_touch']) or not q['ok'] for q,_ in R.values()),'| least gap of a hand: min %.0f p5 %.0f p25 %.0f median %.0f mm; <5 mm: %d  <10: %d'%(mn.min(),np.percentile(mn,5),np.percentile(mn,25),np.median(mn),(mn<5).sum(),(mn<10).sum()))
        ow=np.array([1000*min(a[a[:,1]>=2][:150,4].min(),a[a[:,1]>=2][:150,13].min()) for q,a in R.values()]); print('   least gap to the tote just set down while the hands leave: p5 %.0f median %.0f | aim |x|,|y| max %.0f %.0f, deepest %.1f'%(np.percentile(ow,5),np.median(ow),*[1000*max(abs(q['err_aim'][c]) for q,a in R.values() if q.get('err_aim')) for c in (0,1)],100*max(q['max_in_b'] for q,a in R.values())))
        for s in (0,3):
            k=M[:,1]==s
            if k.any(): print('   slot',s,'median (min) by phase, left/right:',' | '.join('%s %.0f (%.0f) / %.0f (%.0f)'%(PH[p],np.median(M[k,2+2*p]),M[k,2+2*p].min(),np.median(M[k,3+2*p]),M[k,3+2*p].min()) for p in range(4)))
