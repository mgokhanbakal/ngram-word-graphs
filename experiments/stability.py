"""Mean pairwise overlap@10 between the 10 seeds of each stochastic model. usage: stability.py corpus"""
import sys,json,glob,re,numpy as np
from itertools import combinations
c=sys.argv[1]; V=open(f"corpus/{c}/vocab.txt",encoding="utf-8").read().split("\n"); ix={w:i for i,w in enumerate(V)}; Q=[ix[w] for w in json.load(open(f"runs/{c}/query_order.json"))[:200]]
for t in ["w2v_cbow","w2v_sg"]+[f"n2v_G{k}_t10_und" for k in range(1,9)]:
    L=[]
    for f in sorted(glob.glob(f"runs/{c}/{t}_s*.npz")):
        z=np.load(f); nd=z["nodes"]; l=[]
        if "rows" in z.files:
            R=z["rows"]
            for q,i in enumerate(Q):
                r=np.where(np.isfinite(R[q]),R[q],-9); r[nd==i]=-9; l.append(None if r.max()<=-9 else set(nd[np.argpartition(-r,10)[:10]].tolist()))
        else:
            for q in range(200): l.append(None if z["topv"][q][0]<=-9 else set(nd[z["top"][q][:10]].tolist()))
        L.append(l)
    o=[np.mean([len(a[q]&b[q])/10 for a,b in combinations(L,2)]) for q in range(200) if L[0][q]]
    print(c,t,len(L),len(o),"%.3f"%np.mean(o),"sd over queries %.3f"%np.std(o,ddof=1))
