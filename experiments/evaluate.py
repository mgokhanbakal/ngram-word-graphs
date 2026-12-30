"""Evaluation as fixed in Experiment_plan.md. usage: evaluate.py corpus -> results/<c>_*.tsv"""
import sys,os,json,glob,re,csv,numpy as np
from collections import defaultdict
from scipy.stats import wilcoxon,spearmanr,rankdata,t as tdist
c=sys.argv[1]; R=f"runs/{c}"; os.makedirs("results",exist_ok=True)
vocab=open(f"corpus/{c}/vocab.txt",encoding="utf-8").read().split("\n"); F=np.load(f"corpus/{c}/ngrams.npz")["uni"]; IX={w:i for i,w in enumerate(vocab)}
K=json.load(open("external/mesh_words.json")); QW=json.load(open(f"{R}/query_order.json")); D=json.load(open(f"corpus/{c}/queries.json")); NQ=len(D["queries"]); BIN=[q["bin"] for q in D["queries"]]
key=[set(K[w][0]) if w in K else set() for w in vocab]; inv=defaultdict(set)
for i,k in enumerate(key):
    if F[i]>=10:
        for x in k: inv[x].add(i)
REL=[]
for w in QW: REL.append(set().union(*[inv[x] for x in key[IX[w]]])-{IX[w]} if key[IX[w]] else set())
disc=1/np.log2(np.arange(2,12)); ideal=np.array([disc[:min(10,len(r))].sum() if r else np.nan for r in REL])
def expected(sc,rel,idx):
    """expected P@10, nDCG@10 gain and P(in top 10) under random order of ties; sc sorted descending, covers the tie group at rank 10"""
    p=np.zeros(len(sc)); g=0.0; i=0
    while i<len(sc) and i<10:
        j=i
        while j<len(sc) and sc[j]==sc[i]: j+=1
        h=min(j,10)-i; p[i:j]=h/(j-i); g+=rel[i:j].mean()*disc[i:min(j,10)].sum(); i=j
    return (p*rel).sum()/10,g,p
def top(row,qi,nodes,allow=None):
    s=row.copy(); s[nodes==qi]=-np.inf
    if allow is not None: s[~allow]=-np.inf
    s[~np.isfinite(s)]=-np.inf
    if len(s)>10: th=np.partition(s,-10)[-10]; k=np.where((s>=th)&(s>-np.inf))[0]
    else: k=np.where(s>-np.inf)[0]
    o=k[np.argsort(-s[k],kind="stable")]; return nodes[o],s[o]
def lists(z,allow=None):
    nodes=z["nodes"]; out=[]
    for q,w in enumerate(QW):
        qi=IX[w]
        if "rows" in z.files:
            r=ROW(z)[q]; out.append(None if not np.isfinite(r).any() else top(r,qi,nodes,allow))
        else:
            if z["topv"][q][0]<=-9 or not np.isfinite(z["topv"][q][0]): out.append(None); continue
            k=nodes[z["top"][q]]; v=z["topv"][q]; ok=(v>-9)&(k!=qi); out.append((k[ok],v[ok]))
    return out
_c={}
def ROW(z):
    f=z.zip.filename  # keyed by file, since id() can be reused after garbage collection
    if f not in _c: _c.clear(); _c[f]=z["rows"]
    return _c[f]
def score(L):
    P=np.full(len(QW),np.nan); N=P.copy(); M=P.copy()
    for q,l in enumerate(L):
        if l is None or not REL[q]: continue
        rel=np.array([float(x in REL[q]) for x in l[0]]); P[q],g,p=expected(l[1],rel,None); N[q]=g/ideal[q]; M[q]=sum(pi for pi,x in zip(p,l[0]) if key[x])/10
    return P,N,M
def chance(nodes):
    s=set(nodes.tolist()); return np.mean([len(REL[q]&s)/(len(s)-1) for q in range(NQ) if IX[QW[q]] in s])
def runs(tag):
    a=sorted(glob.glob(f"{R}/{tag}.npz")) or sorted(glob.glob(f"{R}/{tag}_s*.npz"),key=lambda x:int(re.search(r"_s(\d+)",x)[1])); return [np.load(x) for x in a]
tags=sorted({re.sub(r"(_s\d+)?\.npz$","",os.path.basename(f)) for f in glob.glob(f"{R}/*_*.npz") if "tmp" not in f}); S={}; W=lambda n,h,rows:csv.writer(open(f"results/{c}_{n}.tsv","w",newline="",encoding="utf-8"),delimiter="\t").writerows([h]+rows)
b=np.load(f"{R}/bench.npz"); ci=lambda x:(np.nan if len(x)<2 else tdist.ppf(.975,len(x)-1)*np.std(x,ddof=1)/len(x)**.5)
rows=[]; L1={}; PR={}
for t in tags:
    Z=runs(t); LL=[lists(z) for z in Z]; X=[score(l) for l in LL]; P,N,M=[np.array([x[i] for x in X]) for i in range(3)]; PR[t]=np.array([z["pairs"] for z in Z],float); L1[t]=LL
    S[t]=(P.mean(0),N.mean(0)); v=P[:,:NQ]; n=N[:,:NQ]; cov=np.isfinite(v[0]).sum(); ps=np.nanmean(v,1); ns=np.nanmean(n,1)
    z=Z[0]; rows.append([t,len(Z),int(z["n"]),int(z["m"]) if "m" in z.files else "",int(cov),NQ,ps.mean(),ps.std(ddof=1) if len(Z)>1 else "",ci(ps) if len(Z)>1 else "",ns.mean(),ns.std(ddof=1) if len(Z)>1 else "",ci(ns) if len(Z)>1 else "",np.nansum(v,1).mean()/NQ,np.nansum(n,1).mean()/NQ,np.nanmean([x[2][:NQ] for x in X]),chance(z["nodes"]),np.nanmean(P[:,NQ:]) if np.isfinite(P[:,NQ:]).any() else ""]+[np.nanmean(v[:,[q for q in range(NQ) if BIN[q]==bn]]) if np.isfinite(v[:,[q for q in range(NQ) if BIN[q]==bn]]).any() else "" for bn in ("10+","50+","250+","1250+")])
W("mesh",["system","runs","nodes","edges","queries_covered","queries","P@10","P_sd_seeds","P_ci95","nDCG@10","N_sd_seeds","N_ci95","P@10_missing0","nDCG_missing0","share_neighbors_in_MeSH","P@10_chance","P@10_original_five","P_f10","P_f50","P_f250","P_f1250"],rows)
def holm(p):
    o=np.argsort(p); a=np.empty(len(p)); m=0
    for r,i in enumerate(o): m=max(m,min(1,p[i]*(len(p)-r))); a[i]=m
    return a
def boot(x,y,B=5000,seed=1):
    r=np.random.default_rng(seed); n=x.shape[-1]; out=[]
    rs=lambda A,yy:np.mean([spearmanr(q,yy)[0] for q in A])
    for _ in range(B//(1 if len(x)==1 else 5)):
        i=r.integers(0,n,n); out.append(rs(x[:,i],y[i]))
    return out
PL=[("G3","G2"),("G3","G1"),("G5","G6"),("G5","G4"),("G5","G3"),("G3","G7"),("G3","G8")]; rows=[]
for m in ("simrank","n2v"):
    for mi,mn in ((0,"P@10"),(1,"nDCG@10")):
        rr=[]
        for x,y in PL:
            a,bb=S.get(f"{m}_{x}_t10_und"),S.get(f"{m}_{y}_t10_und")
            if a is None or bb is None: continue
            u,v=a[mi][:NQ],bb[mi][:NQ]; k=np.isfinite(u)&np.isfinite(v); d=np.round(u[k]-v[k],12); nz=d!=0
            p=wilcoxon(d[nz]).pvalue if nz.sum()>5 else 1.0; r_=rankdata(abs(d[nz])); rb=(r_[d[nz]>0].sum()-r_[d[nz]<0].sum())/r_.sum() if nz.any() else 0
            g=np.random.default_rng(1); bs=d[g.integers(0,len(d),(10000,len(d)))].mean(1); rr.append([m,mn,x,y,int(k.sum()),u[k].mean(),v[k].mean(),d.mean(),*np.percentile(bs,[2.5,97.5]),rb,p])
        for q,h in zip(rr,holm(np.array([q[-1] for q in rr])) if rr else []): rows.append(q+[h])
W("paired_mesh",["method","metric","A","B","queries","mean_A","mean_B","diff","ci_lo","ci_hi","rank_biserial","p","p_holm"],rows)
rows=[]; 
for nm in ("sim","rel","mayo"):
    I=b["name"]==nm; y=b["y"]
    for t in tags:
        X=PR[t][:,I]; k=np.isfinite(X).all(0); yy=y[I][k]
        if k.sum()<10: rows.append([nm,t,int(k.sum()),int(I.sum())]+[""]*4); continue
        rs=[spearmanr(q[k],yy)[0] for q in X]; bs=np.percentile(boot(X[:,k],yy,2000),[2.5,97.5]); rows.append([nm,t,int(k.sum()),int(I.sum()),np.mean(rs),np.std(rs,ddof=1) if len(rs)>1 else "",*bs])
W("expert",["benchmark","system","pairs_covered","pairs_total","spearman","sd_seeds","ci_lo","ci_hi"],rows)
rows=[]; I=b["name"]=="sim"
for m in ("simrank","n2v"):
    rr=[]
    for x,y in PL:
        A,B_=PR.get(f"{m}_{x}_t10_und"),PR.get(f"{m}_{y}_t10_und")
        if A is None or B_ is None: continue
        k=I&np.isfinite(A).all(0)&np.isfinite(B_).all(0); yy=b["y"][k]
        if k.sum()<10: continue
        A,B_=A[:,k],B_[:,k]; f=lambda i:np.mean([spearmanr(q[i],yy[i])[0] for q in A])-np.mean([spearmanr(q[i],yy[i])[0] for q in B_]); d=f(np.arange(k.sum())); g=np.random.default_rng(1)
        bs=np.array([f(g.integers(0,k.sum(),k.sum())) for _ in range(2000 if len(A)==1 else 1000)]); p=min(1,2*min((bs<=0).mean()+1/len(bs),(bs>=0).mean()+1/len(bs))); rr.append([m,x,y,int(k.sum()),d,*np.nanpercentile(bs,[2.5,97.5]),p])
    for q,h in zip(rr,holm(np.array([q[-1] for q in rr])) if rr else []): rows.append(q+[h])
W("paired_expert",["method","A","B","pairs","diff_spearman","ci_lo","ci_hi","p","p_holm"],rows)
# common pairs across main undirected systems + Word2Vec
core=[t for t in tags if t.startswith(("w2v","biow")) or re.search(r"_G[1237-8]_t10_und",t)]; k=I&np.all([np.isfinite(PR[t]).all(0) for t in core],0) if core else I
W("expert_common",["system","pairs","spearman_sim"],[[t,int(k.sum()),np.mean([spearmanr(q[k],b["y"][k])[0] for q in PR[t]])] for t in core] if k.sum()>=10 else [])
# agreement with Word2Vec, unpooled, over the words of each graph
rows=[]
for w in ("w2v_cbow","w2v_sg"):
    Zw=runs(w)
    for t in tags:
        if t.startswith(("w2v","biow")) or not Zw: continue
        ov=[]
        for s,l in enumerate(L1[t]):
            zw=Zw[s%len(Zw)]; al=np.isin(zw["nodes"],np.load(sorted(glob.glob(f"{R}/{t}*.npz"))[0])["nodes"]); lw=lists(zw,al)
            for q in range(NQ):
                if l[q] is None or lw[q] is None: continue
                p=expected(l[q][1],np.zeros(len(l[q][0])),None)[2]; T=set(lw[q][0][:10].tolist()); ov.append((s,q,sum(pi for pi,x in zip(p,l[q][0]) if x in T)/10))
        o=np.array(ov); 
        if len(o): e=[o[o[:,0]==s,2].mean() for s in np.unique(o[:,0])]; rows.append([t,w,len(np.unique(o[:,1])),np.mean(e),np.std(e,ddof=1) if len(e)>1 else ""])
W("agreement",["system","word2vec","queries","overlap@10","sd_seeds"],rows); print("evaluated",c,len(tags),"systems",flush=True)
