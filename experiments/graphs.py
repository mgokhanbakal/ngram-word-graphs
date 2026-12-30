"""Graphs G1-G8 as edge arrays. Undirected weight of {u,v} = w(u,v)+w(v,u) (self-loops kept once)."""
import numpy as np
def load(c):
    z=np.load(f"corpus/{c}/ngrams.npz"); return {k:z[k] for k in z.files}, open(f"corpus/{c}/vocab.txt",encoding="utf-8").read().split("\n")
def agg(a,b,w,V,directed):
    a=a.astype(np.int64); b=b.astype(np.int64)
    if not directed: a,b=np.minimum(a,b),np.maximum(a,b)
    u,i=np.unique(a*V+b,return_inverse=True); return u//V,u%V,np.bincount(i,weights=w)
def positions(z,th,V,directed):                      # th: {order: threshold}; weight = retained n-gram positions
    A,B=[],[]
    for n,t in th.items():
        g=z[f"g{n}"][z[f"c{n}"]>=t]
        for j in range(n-1): A.append(g[:,j]); B.append(g[:,j+1])
    A,B=np.concatenate(A),np.concatenate(B); return agg(A,B,np.ones(len(A)),V,directed)
def bigram_freq(z,t,V,directed):
    k=z["c2"]>=t; g=z["g2"][k]; return agg(g[:,0],g[:,1],z["c2"][k].astype(float),V,directed)
def window(c,z,w,nodes,m,V):
    d=np.load(f"corpus/{c}/tokens.npz"); tok=d["tokens"].astype(np.int64); sent=d["sent"]; end=np.repeat(sent[1:],np.diff(sent))
    R=np.full(V,-1,np.int64); R[nodes]=np.arange(len(nodes)); r=R[tok]; n=len(nodes); acc=None; i0=np.arange(len(tok))
    for s in range(1,w+1):
        i=i0[i0+s<end]; a,b=r[i],r[i+s]; k=(a>=0)&(b>=0); a,b=a[k],b[k]
        u,ct=np.unique(np.minimum(a,b)*n+np.maximum(a,b),return_counts=True)
        if acc is None: acc=(u,ct)
        else:
            x=np.concatenate([acc[0],u]); y=np.concatenate([acc[1],ct]); q,iv=np.unique(x,return_inverse=True); acc=(q,np.bincount(iv,weights=y))
    u,ct=acc; o=np.lexsort((u,-ct))[:m]; return nodes[u[o]//n],nodes[u[o]%n],ct[o].astype(float)
def uni(t): return {n:t for n in (2,3,4,5)}
def var(t): return {2:10*t,3:5*t,4:2*t,5:t}
def build(c,code,t,directed=False,z=None,vocab=None):
    if z is None: z,vocab=load(c)
    V=len(vocab)
    if code=="G1": a,b,w=positions(z,{2:t},V,directed); w=np.ones(len(w))
    elif code=="G2": a,b,w=bigram_freq(z,t,V,directed)
    elif code=="G3": a,b,w=positions(z,uni(t),V,directed)
    elif code in("G4","G5"):
        a,b,w=positions(z,var(t),V,directed)
        if code=="G4": w=np.ones(len(w))
    elif code=="G6":
        m=len(build(c,"G5",t,directed,z,vocab)[0]); lo,hi=10,int(z["c2"].max()); size=lambda q:len(bigram_freq(z,q,V,directed)[0])
        while hi-lo>1:
            q=(lo+hi)//2
            if size(q)>=m: lo=q
            else: hi=q
        q=lo if abs(size(lo)-m)<=abs(size(hi)-m) else hi; a,b,w=bigram_freq(z,q,V,directed)
    elif code in("G7","G8"):
        g=build(c,"G3",t,False,z,vocab); a,b,w=window(c,z,5 if code=="G7" else 10,np.unique(np.concatenate(g[:2])),len(g[0]),V)
    return a,b,w
