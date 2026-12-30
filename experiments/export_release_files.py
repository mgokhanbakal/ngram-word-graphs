"""Builds the released corpus and output files in data/new_corpora/. Contains no abstract text. Run from experiments/."""
import sys,os,gzip,json,glob,re,shutil,numpy as np
sys.path.insert(0,"."); import graphs
D="../data/new_corpora/"; os.makedirs(D,exist_ok=True)
def gz(p): return gzip.GzipFile(p,"wb",mtime=0)
def table(p,h,rows):
    with gz(p) as f:
        f.write(("\t".join(h)+"\n").encode()); buf=[]
        for r in rows: buf.append("\t".join(map(str,r)))
        f.write(("\n".join(buf)+"\n").encode())
for c in ("leukemia","bladder_cancer"):
    o=D+c; os.makedirs(o,exist_ok=True); z,V=graphs.load(c); IX={w:i for i,w in enumerate(V)}
    for f in ("query.json","queries.json","ngram_stats.json","missing_pmids.txt"): shutil.copy(f"corpus/{c}/{f}",o)
    with gz(o+"/pmids.txt.gz") as f: f.write(open(f"corpus/{c}/pmids.txt","rb").read().replace(b"\r",b""))
    u=z["uni"]; k=np.lexsort((np.arange(len(u)),-u)); table(o+"/unigram.tsv.gz",["word","count"],((V[i],u[i]) for i in k if u[i]>=10))
    for n,nm in ((2,"bigram"),(3,"trigram"),(4,"fourgram"),(5,"fivegram")):
        k=np.argsort(-z[f"c{n}"],kind="stable"); table(f"{o}/{nm}.tsv.gz",["ngram","count"],((" ".join(V[j] for j in z[f"g{n}"][i]),z[f"c{n}"][i]) for i in k))
    for g in ("G7","G8"):
        a,b,w=graphs.build(c,g,10,False,z,V); table(f"{o}/{g}_t10_edges.tsv.gz",["word1","word2","weight"],((V[x],V[y],int(q)) for x,y,q in zip(a,b,w)))
    b=dict(np.load(f"runs/{c}/bench.npz")); QW=json.load(open(f"runs/{c}/query_order.json")); N,P=[],[]
    for f in sorted(glob.glob(f"runs/{c}/*_*.npz")):
        t=os.path.basename(f)[:-4]; z2=np.load(f); z2=type("Z",(dict,),{"files":property(lambda s:list(s))})({k:z2[k] for k in z2.files}); m=re.match(r"(simrank|n2v|w2v|biowordvec)_(.*?)(?:_s(\d+))?$",t); s=m[3] or "-"; nm=(m[1]+"_"+m[2]); nd=z2["nodes"]
        if "top" in z2.files: top,val=z2["top"][:,:10],z2["topv"][:,:10]
        else:
            R=np.where(np.isnan(z2["rows"]),-9,z2["rows"]); q={int(x):i for i,x in enumerate(nd)}
            for i,w in enumerate(QW):
                j=q.get(IX[w])
                if j is not None: R[i,j]=-9
            top=np.argsort(-R,axis=1,kind="stable")[:,:10]; val=np.take_along_axis(R,top,1)
        for i,w in enumerate(QW):
            if val[i,0]<=-8: continue
            N.append((nm,s,w," ".join(f"{V[nd[x]]}:{y:.5f}" for x,y in zip(top[i],val[i]))))
        pr=z2["pairs_all"] if "pairs_all" in z2.files else z2["pairs"]; P+=[(nm,s,b["name"][i],V[b["a"][i]],V[b["b"][i]],f"{pr[i]:.6f}") for i in np.where(~np.isnan(pr))[0]]
    table(o+"/top10_neighbors.tsv.gz",["model","seed","query","neighbors"],N); table(o+"/benchmark_scores.tsv.gz",["model","seed","benchmark","word1","word2","score"],P); print(c,"neighbor rows",len(N),"pair rows",len(P),"runs",len({x[:2] for x in N}),flush=True)
