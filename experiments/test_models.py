"""Checks: SimRank vs archived scores; weights vs brute force on a toy; walks respect edges and weights."""
import sys,numpy as np; sys.path.insert(0,".")
from simrank_np import load_graphml; from models import *; from models import _walks; import scipy.sparse as sp,time
R=".."
for d,f in (("undirected","consolidated_graphs/balanced_threshold/Consolidated_threshold_500_balanced_undirected"),("directed","consolidated_graphs/balanced_threshold/Consolidated_threshold_250_balanced_directed")):
    nodes,idx,A,_=load_graphml(f"{R}/data/graphml/bladder_cancer/{f}.graphml"); S,it=simrank(sp.csr_matrix(A)); m=0
    for l in open(f"{R}/results/top10_neighbors/simrank/custom/bladder_cancer/{f.replace('balanced_threshold/C','balanced/c')}.txt",encoding="utf-8"):
        p=l.rstrip("\n").split("\t")
        for x in p[1:]: w,s=x.rsplit(", ",1); m=max(m,abs(S[idx[p[0]],idx[w]]-float(s)))
    print("simrank",d,"iters",it,"max diff vs archive",m); assert m<2e-4
    n=len(nodes); M=sp.csr_matrix(A); M.sort_indices(); W=_walks(M.indptr.astype(np.int64),M.indices.astype(np.int64),np.cumsum(M.data),50,80,1)
    a,b=W[:,:-1].ravel(),W[:,1:].ravel(); k=b>=0; T=np.zeros((n,n)); np.add.at(T,(a[k],b[k]),1); assert not (T[A==0]>0).any()
    out=T.sum(1); h=out>3000; e=A[h]/A[h].sum(1,keepdims=True); print("  walks: max |observed-expected transition prob|",abs(T[h]/out[h][:,None]-e).max().round(3),"on",h.sum(),"nodes"); 
import tempfile,os,graphs
os.makedirs("corpus/_toy",exist_ok=True); rng=np.random.default_rng(0); s=[rng.integers(0,6,rng.integers(1,15)) for _ in range(400)]
np.savez("corpus/_toy/tokens.npz",tokens=np.concatenate(s).astype(np.int32),sent=np.r_[0,np.cumsum([len(x) for x in s])],doc=[0,400]); open("corpus/_toy/vocab.txt","w").write("\n".join("abcdef"))
import subprocess; subprocess.run([sys.executable,"ngrams.py","_toy"],check=True,stdout=subprocess.DEVNULL)
from collections import Counter
F={n:Counter(tuple(x[i:i+n].tolist()) for x in s for i in range(len(x)-n+1)) for n in range(1,6)}; z,v=graphs.load("_toy")
for n in range(2,6): assert {tuple(g):c for g,c in zip(z[f"g{n}"].tolist(),z[f"c{n}"].tolist())}=={g:c for g,c in F[n].items() if c>=10}
def bf(th,d):
    w=Counter()
    for n,t in th.items():
        for g,c in F[n].items():
            if c>=t:
                for p in zip(g,g[1:]): w[p if d else (min(p),max(p))]+=1
    return w
for code,th in (("G3",graphs.uni(10)),("G5",graphs.var(1) if 0 else graphs.var(10))):
    for d in (0,1): a,b,w=graphs.build("_toy",code,10,bool(d)); assert dict(zip(zip(a.tolist(),b.tolist()),w.tolist()))==dict(bf(th,d)),code
g1,g3=graphs.build("_toy","G1",20),graphs.build("_toy","G3",20); assert (g1[0]==g3[0]).all() and (g1[1]==g3[1]).all()
for code,wd in (("G7",5),("G8",10)):
    w=Counter((min(x[i],x[i+j]),max(x[i],x[i+j])) for x in [y.tolist() for y in s] for i in range(len(x)) for j in range(1,wd+1) if i+j<len(x)); a,b,c=graphs.build("_toy",code,10); assert all(w[(p,q)]==r for p,q,r in zip(a.tolist(),b.tolist(),c.tolist())); assert min(c)>=max([r for k,r in w.items() if k not in set(zip(a.tolist(),b.tolist()))] or [0])
print("toy graph checks passed")
for n in (8000,): 
    M=sp.random(n,n,density=150000/n/n,format="csr",random_state=1); M=M+M.T; t=time.time(); S,it=simrank(M); print("speed n",n,"nnz",M.nnz,"iters",it,"%.1fs"%(time.time()-t))
