"""Resumable experiment runner. usage: run.py corpus stage(main|w2v|sens) threads"""
import sys,os,json,time,csv,re,numpy as np
import graphs; from models import *; import numba
from nltk.stem import WordNetLemmatizer
c,stage,TH=sys.argv[1],sys.argv[2],int(sys.argv[3]); numba.set_num_threads(TH)
z,vocab=graphs.load(c); IX={w:i for i,w in enumerate(vocab)}; F=z["uni"]; out=f"runs/{c}"; os.makedirs(out,exist_ok=True); tmp=f"runs/tmp_{c}_{stage}.txt"
Q=json.load(open(f"corpus/{c}/queries.json")); QW=list(dict.fromkeys([q["word"] for q in Q["queries"]]+Q["original_five"])); QI=np.array([IX[w] for w in QW])
L=WordNetLemmatizer(); CL=lambda s:re.sub(r"[^0-9a-z #+_]","",s.strip().lower())
def norm(t):
    t=CL(t)
    if not t or " " in t: return -1
    k=[IX[w] for w in {t,L.lemmatize(t,"n")} if w in IX]; return max(k,key=lambda i:F[i]) if k else -1
def bench():
    R=[]
    for n,f,a,b in (("sim","UMNSRS_similarity","Term1","Term2"),("rel","UMNSRS_relatedness","Term1","Term2"),("mayo","MayoSRS","TERM1","TERM2")):
        for r in csv.DictReader(open(f"external/{f}.csv",encoding="utf-8-sig")): R.append((n,norm(r[a]),norm(r[b]),float(r["Mean"])))
    return R
B=bench(); np.savez(f"{out}/bench.npz",name=np.array([b[0] for b in B]),a=[b[1] for b in B],b=[b[2] for b in B],y=[b[3] for b in B]); json.dump(QW,open(f"{out}/query_order.json","w"))
PA,PB=np.array([b[1] for b in B]),np.array([b[2] for b in B])
def loc(nodes,x):
    p=np.searchsorted(nodes,x); p=np.minimum(p,len(nodes)-1); return np.where(nodes[p]==x,p,-1)
def done(n): return os.path.exists(f"{out}/{n}.npz")
def save(_f,**k): np.savez_compressed(f"{out}/{_f}.tmp.npz",**k); os.replace(f"{out}/{_f}.tmp.npz",f"{out}/{_f}.npz"); print(time.strftime("%H:%M:%S"),c,_f,{a:(round(float(b),1)) for a,b in k.items() if a.startswith("t_") or a in("n","m","iters")},flush=True)
def rows_emb(E,nodes,cand=None):
    X=E/np.linalg.norm(E,axis=1,keepdims=True); q,a,b=loc(nodes,QI),loc(nodes,PA),loc(nodes,PB); ok=(a>=0)&(b>=0)
    pr=np.full(len(PA),np.nan,np.float32); pr[ok]=(X[a[ok]]*X[b[ok]]).sum(1); R=np.full((len(QI),len(nodes)),np.nan,np.float32); R[q>=0]=X[q[q>=0]]@X.T; return R,pr
def graph_jobs(cfg,seeds=10):
    for code,t,d in cfg:
        tag=f"{code}_t{t}_{'dir' if d else 'und'}"
        if done(f"simrank_{tag}") and all(done(f"n2v_{tag}_s{s}") for s in range(1,seeds+1)): continue
        t0=time.time(); a,b,w=graphs.build(c,code,t,d,z,vocab); nodes,M=csr(a,b,w,d); tg=time.time()-t0
        if not done(f"simrank_{tag}"):
            t0=time.time(); S,it=simrank(M); q,x,y=loc(nodes,QI),loc(nodes,PA),loc(nodes,PB); ok=(x>=0)&(y>=0)
            pr=np.full(len(PA),np.nan,np.float32); pr[ok]=S[x[ok],y[ok]]; R=np.full((len(QI),len(nodes)),np.nan,np.float32); R[q>=0]=S[q[q>=0]]; del S
            save(f"simrank_{tag}",nodes=nodes,rows=R,pairs=pr,n=len(nodes),m=len(a),iters=it,t_graph=tg,t_sim=time.time()-t0)
        for s in range(1,seeds+1):
            if done(f"n2v_{tag}_s{s}"): continue
            E,tw,tt=node2vec(M,s,TH,tmp); R,pr=rows_emb(E,nodes)
            R2=np.where(np.isnan(R),-9,R); q=loc(nodes,QI); g=q>=0; R2[np.where(g)[0],q[g]]=-9; top=np.argsort(-R2,axis=1)[:,:50]
            save(f"n2v_{tag}_s{s}",nodes=nodes,top=top,topv=np.take_along_axis(R2,top,1),pairs=pr,n=len(nodes),m=len(a),t_walk=tw,t_train=tt)
if stage=="main": graph_jobs([(k,10,False) for k in ("G3","G2","G1","G5","G6","G4","G7","G8")])
if stage=="sens":
    graph_jobs([(k,t,False) for t in (250,100,50,20) for k in ("G3","G2")]+[(k,t,False) for t in (50,20) for k in ("G5","G6")]+[(k,10,True) for k in ("G3","G2","G5")])
if stage=="smoke": graph_jobs([("G3",250,False),("G5",50,False)],seeds=1)
if stage=="w2v":
    a,b,_=graphs.build(c,"G3",10,False,z,vocab); nodes=np.unique(np.concatenate([a,b])); d=np.load(f"corpus/{c}/tokens.npz"); tok,sent=d["tokens"],d["sent"]
    if not os.path.exists(tmp):
        with open(tmp,"w") as f:
            for i in range(len(sent)-1): f.write(" ".join(map(str,tok[sent[i]:sent[i+1]].tolist()))+"\n")
    for s in range(1,11):
        for sg in (0,1):
            nm=f"w2v_{'sg' if sg else 'cbow'}_s{s}"
            if done(nm): continue
            t0=time.time(); wv=train(tmp,s,TH,sg); tt=time.time()-t0; E=np.stack([wv[str(i)] for i in nodes]); R,pr=rows_emb(E,nodes)
            allv=np.array(sorted(int(k) for k in wv.index_to_key)); X=lambda i:wv[str(i)]/np.linalg.norm(wv[str(i)]); pa=np.array([float(X(p)@X(q)) if p>=0 and q>=0 and str(p) in wv and str(q) in wv else np.nan for p,q in zip(PA,PB)],np.float32)
            save(nm,nodes=nodes,rows=R,pairs=pr,pairs_all=pa,n=len(allv),t_train=tt)
if stage=="bwv":
    fn="external/BioWordVec_PubMed_MIMICIII_d200.vec.bin"; assert os.path.getsize(fn)==13451441787
    a,b,_=graphs.build(c,"G3",10,False,z,vocab); nodes=np.unique(np.concatenate([a,b])); t0=time.time()
    want={vocab[i]:i for i in set(nodes.tolist())|set(PA[PA>=0].tolist())|set(PB[PB>=0].tolist())}; got={}
    with open(fn,"rb",buffering=1<<24) as f:
        n,dim=map(int,f.readline().split()); buf=b""; 
        for _ in range(n):
            w=bytearray()
            while True:
                ch=f.read(1)
                if ch==b" " or not ch: break
                if ch!=b"\n": w+=ch
            v=f.read(4*dim); k=want.get(w.decode("utf-8","ignore"))
            if k is not None and k not in got: got[k]=np.frombuffer(v,np.float32)
    E=np.stack([got.get(i,np.full(dim,np.nan,np.float32)) for i in nodes.tolist()]); R,pr=rows_emb(E,nodes); u=lambda i:got[i]/np.linalg.norm(got[i])
    pa=np.array([u(p)@u(q) if p in got and q in got else np.nan for p,q in zip(PA.tolist(),PB.tolist())],np.float32); save("biowordvec_ext",nodes=nodes,rows=R,pairs=pr,pairs_all=pa,n=len(got),t_load=time.time()-t0)
print("STAGE DONE",c,stage,flush=True)
