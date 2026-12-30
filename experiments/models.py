"""SimRank (networkx definition, float32, parallel) and Node2Vec (p=q=1, 10 walks x 80 steps) on an edge list."""
import numpy as np, numba as nb, scipy.sparse as sp, time
def csr(a,b,w,directed):
    nodes=np.unique(np.concatenate([a,b])); i,j=np.searchsorted(nodes,a),np.searchsorted(nodes,b); n=len(nodes)
    if directed: M=sp.csr_matrix((w,(i,j)),(n,n))
    else:
        k=i!=j; M=sp.csr_matrix((np.r_[w,w[k]],(np.r_[i,j[k]],np.r_[j,i[k]])),(n,n))
    M.sort_indices(); return nodes,M
@nb.njit(parallel=True,fastmath=True)
def _spT(ptr,ind,val,S,out,c):                      # out = c * (Pt @ S)^T ; S symmetric
    n=S.shape[0]; bs=32
    for b in nb.prange((n+bs-1)//bs):
        lo=b*bs; hi=min(n,lo+bs); buf=np.empty((bs,n),np.float32)
        for i in range(lo,hi):
            r=buf[i-lo]; r[:]=0
            for k in range(ptr[i],ptr[i+1]):
                v=val[k]*c; s=S[ind[k]]
                for j in range(n): r[j]+=v*s[j]
        for j in range(n):
            for i in range(lo,hi): out[j,i]=buf[i-lo,j]
@nb.njit
def _rowdiff(a,b):
    x=0.0
    for j in range(a.shape[0]): x=max(x,abs(a[j]-b[j]))
    return x
@nb.njit(parallel=True)
def _maxdiff(A,B):
    m=np.zeros(A.shape[0])
    for i in nb.prange(A.shape[0]): m[i]=_rowdiff(A[i],B[i])
    return m.max()
def simrank(M,C=0.9,tol=1e-4,maxit=1000):
    s=np.asarray(M.sum(0)).ravel(); s[s==0]=1; Pt=(M@sp.diags(1/s)).T.tocsr(); n=M.shape[0]
    p,i,v=Pt.indptr.astype(np.int64),Pt.indices.astype(np.int64),Pt.data.astype(np.float32)
    S=np.eye(n,dtype=np.float32); X=np.empty_like(S); N=np.empty_like(S)
    for it in range(1,maxit+1):
        _spT(p,i,v,S,X,np.float32(1)); _spT(p,i,v,X,N,np.float32(C)); np.fill_diagonal(N,1)   # X=(PtS)^T=S P ; N=(Pt(SP))^T, symmetric
        d=_maxdiff(S,N); S,N=N,S
        if d<=tol: break
    return S,it
@nb.njit(parallel=True)
def _walks(ptr,ind,cum,R,L,seed):
    n=len(ptr)-1; W=np.full((R*n,L),-1,np.int32)
    for k in nb.prange(R*n):
        np.random.seed(seed*1000003+k); u=k%n
        for s in range(L):
            W[k,s]=u; a,b=ptr[u],ptr[u+1]
            if a==b: break
            base=cum[a-1] if a>0 else 0.0; x=base+np.random.random()*(cum[b-1]-base)
            q=np.searchsorted(cum[a:b],x,side="right"); u=ind[a+min(q,b-a-1)]
    return W
def train(path,seed,threads,sg,window=5,epochs=10,dim=100):
    from gensim.models import Word2Vec
    return Word2Vec(corpus_file=path,vector_size=dim,window=window,min_count=2,sg=sg,workers=threads,epochs=epochs,seed=seed).wv
def node2vec(M,seed,threads,tmp,**k):
    t=time.time(); n=M.shape[0]; W=_walks(M.indptr.astype(np.int64),M.indices.astype(np.int64),np.cumsum(M.data.astype(np.float64)),10,80,seed)
    np.random.default_rng(seed).shuffle(W)
    with open(tmp,"w") as f:
        for r in W.tolist(): f.write(" ".join(str(x) for x in r if x>=0)+"\n")
    del W; t1=time.time(); wv=train(tmp,seed,threads,1,**k)
    E=np.full((n,wv.vector_size),np.nan,np.float32); E[[int(x) for x in wv.index_to_key]]=wv.vectors
    return E,t1-t,time.time()-t1
