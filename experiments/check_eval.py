"""Independent recomputation of key results (no code shared with evaluate.py; ties broken at random, 20 repeats)."""
import json,numpy as np
from scipy.stats import spearmanr,wilcoxon
c="leukemia"; V=open(f"corpus/{c}/vocab.txt",encoding="utf-8").read().split("\n"); f=np.load(f"corpus/{c}/ngrams.npz")["uni"]; K=json.load(open("external/mesh_words.json"))
Q=json.load(open(f"runs/{c}/query_order.json"))[:200]; ix={w:i for i,w in enumerate(V)}; rng=np.random.default_rng(7)
kw=[set(K[w][0]) if w in K else set() for w in V]; b=np.load(f"runs/{c}/bench.npz"); I=b["name"]=="sim"
usable={w for w in Q if any(f[j]>=10 and j!=ix[w] and kw[j]&kw[ix[w]] for j in range(len(V)))}
res={}
def one(fn):
    z=np.load(fn); nd=z["nodes"]; out={}
    if "rows" in z.files: R=z["rows"]
    else:
        R=np.full((len(z["top"]),len(nd)),np.nan); np.put_along_axis(R,z["top"].astype(int),z["topv"],1); R[R<-2]=np.nan
    for q,w in enumerate(Q):
        r=R[q].astype(float)
        if w not in usable or not np.isfinite(r).any(): continue
        r[~np.isfinite(r)]=-9; r[nd==ix[w]]=-99; g=kw[ix[w]]; h=[]
        for _ in range(20 if "simrank" in fn else 1):
            o=np.lexsort((rng.random(len(r)),-r))[:10]; h.append(sum(bool(kw[nd[j]]&g) for j in o)/10)
        out[w]=np.mean(h)
    p=z["pairs"][I]; k=np.isfinite(p); return out,spearmanr(p[k],b["y"][I][k])[0]
for m,G in (("n2v","G1"),("n2v","G2"),("n2v","G3"),("n2v","G5"),("simrank","G2"),("simrank","G3")):
    F=[f"runs/{c}/{m}_{G}_t10_und.npz"] if m=="simrank" else [f"runs/{c}/{m}_{G}_t10_und_s{s}.npz" for s in range(1,11)]
    X=[one(x) for x in F]; res[m,G]={w:np.mean([x[0][w] for x in X]) for w in X[0][0]}; print(m,G,len(X[0][0]),"P@10 %.4f"%np.mean(list(res[m,G].values())),"rho %.4f"%np.mean([x[1] for x in X]),flush=True)
for a,d in (("G3","G2"),("G3","G1"),("G5","G3")):
    A,B=res["n2v",a],res["n2v",d]; w=[x for x in A if x in B]; e=np.round([A[x]-B[x] for x in w],10); print(a,d,len(w),"%.4f"%e.mean(),"p=%.4g"%wilcoxon(e[e!=0]).pvalue)
