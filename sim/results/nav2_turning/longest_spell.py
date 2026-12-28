import numpy as np,glob,sys
def longest(f):
    G=np.load(f); t,mode,v,w=G[:,0],G[:,7],G[:,9],G[:,10]; s=(np.abs(v)<.02)&np.isin(mode,(0,1,2)); b=(0,0,0); n=0
    for i in range(len(s)+1):
        if i<len(s) and s[i]: n+=1
        else:
            if n/10>b[0]: a=i-n; W=w[a:i]; b=(n/10,float(np.mean(np.sign(W[1:])!=np.sign(W[:-1]))) if n>2 else 0,t[a],abs(np.degrees(np.unwrap(G[a:i,3])[-1]-G[a,3])))
            n=0
    return b
if __name__=='__main__':
    for o in sys.argv[1:]:
        R=sorted([(*longest(f),f.split('/')[-2][:-7]+f.split('_')[-2]) for f in glob.glob(o)],reverse=True); L=np.array([r[0] for r in R])
        print(o.split('results/')[-1],len(R),'longest spell: median %.1f, >8 s %d, >15 s %d'%(np.median(L),(L>8).sum(),(L>15).sum()),' '.join('%s %.1fs flips %.2f turned %.0f'%(r[4],r[0],r[1],r[3]) for r in R[:5]))
