"""Item 8: SimRank with stored vs corrected undirected weights. usage: weight_impact.py corpus relpath"""
import sys, re, numpy as np, scipy.sparse as sp, time
from audit_weights import load
Q={"bladder_cancer":["cancer","bladder","patient","tumour","disease"],"leukemia":[]}
def matrix(e, idx):
    r=[];c=[];v=[]
    for (a,b),w in e.items():
        i,j=idx[a],idx[b]; r.append(i);c.append(j);v.append(w)
        if i!=j: r.append(j);c.append(i);v.append(w)
    return sp.csr_matrix((v,(r,c)),shape=(len(idx),)*2)
def simrank(A,c=0.9):
    s=np.asarray(A.sum(0)).ravel(); s[s==0]=1
    P=(A@sp.diags(1/s)).tocsr(); PT=P.T.tocsr(); S=np.eye(A.shape[0])
    for it in range(1000):
        N=c*(PT@(PT@S).T).T; np.fill_diagonal(N,1.0)      # S symmetric: P'SP
        if np.allclose(S,N,atol=1e-4): return N
        S=N
    return S
def top(S,k=10):
    T=S.copy(); np.fill_diagonal(T,-1); return np.argsort(-T,axis=1,kind="stable")[:,:k],T
if __name__=="__main__":
    c,rel=sys.argv[1:3]; qs=sys.argv[3].split(","); t0=time.time()
    f=f"../data/graphml/{c}/{rel}_undirected.graphml"
    g=load(f); d=load(f.replace("undirected","directed"))
    nodes=[]; import xml.etree.ElementTree as ET
    nodes=[n.get("id") for n in ET.parse(f).getroot().iter("{http://graphml.graphdrawing.org/xmlns}node")]
    idx={n:i for i,n in enumerate(nodes)}
    fix={(a,b):(d.get((a,b),0)+(d.get((b,a),0) if a!=b else 0)) for (a,b) in g}
    S0=simrank(matrix(g,idx)); S1=simrank(matrix(fix,idx))
    a,T0=top(S0); b,T1=top(S1)
    ov=np.array([len(set(x)&set(y))/10 for x,y in zip(a,b)])
    q=[w for w in qs if w in idx]
    print(c,rel.split("/")[-1],"n",len(nodes),"| all nodes overlap@10 %.3f, identical sets %.1f%%"%(ov.mean(),100*(ov==1).mean()),
      "| query",{w:float(ov[idx[w]]) for w in q},"| max|dS| %.3f mean|dS| %.5f"%(abs(S0-S1).max(),abs(S0-S1).mean()),"%.0fs"%(time.time()-t0),flush=True)
