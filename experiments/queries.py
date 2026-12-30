"""MeSH mapping of single-word terms and the frozen query sample (200 per corpus)."""
import gzip,json,sys,re,numpy as np,xml.etree.ElementTree as ET
from collections import defaultdict
from nltk.stem import WordNetLemmatizer
L=WordNetLemmatizer(); BAD=re.compile(r"[^0-9a-z #+_]"); SP=re.compile(r"[/(){}\[\]\|@,;]")
def mesh():
    M=defaultdict(set); T={}
    for _,r in ET.iterparse(gzip.open("external/desc2026.gz")):
        if r.tag!="DescriptorRecord": continue
        ui=r.findtext("DescriptorUI"); T[ui]=[t.text for t in r.iter("TreeNumber")]
        for t in r.iter("Term"):
            s=t.findtext("String")
            if len(s.split())!=1 or "," in s: continue
            w=BAD.sub("",SP.sub(" ",s.lower())).split()
            if len(w)==1 and len(w[0])>1: M[L.lemmatize(w[0],"n")].add(ui); M[w[0]].add(ui)
        r.clear()
    return M,T
def keys(uis,T): return {".".join(t.split(".")[:2]) for u in uis for t in T[u] if "." in t}|set(uis)
def group(uis,T):
    c=[t for u in uis for t in T[u]]
    for n,f in (("disease",lambda x:x[0]=="C" or x[:3]=="F03"),("chemical",lambda x:x[0]=="D"),("anatomy",lambda x:x[0]=="A")):
        if any(f(x) for x in c): return n
    return "other"
if __name__=="__main__":
    M,T=mesh(); print("single-word MeSH forms",len(M)); json.dump({w:[sorted(keys(u,T)),group(u,T)] for w,u in M.items() if any(T[x] for x in u)},open("external/mesh_words.json","w"))
    K=json.load(open("external/mesh_words.json"))
    five={"leukemia":["disease","cancer","leukemia","patient","blood"],"bladder_cancer":["disease","cancer","bladder","patient","tumour"]}
    for c in sys.argv[1:]:
        vocab=open(f"corpus/{c}/vocab.txt",encoding="utf-8").read().split("\n"); f=np.load(f"corpus/{c}/ngrams.npz")["uni"]
        W=[(w,int(n)) for w,n in zip(vocab,f) if n>=10 and w in K]; inv=defaultdict(set)
        for w,_ in W:
            for k in K[w][0]: inv[k].add(w)
        E=[(w,n) for w,n in W if len(set().union(*(inv[k] for k in K[w][0])))>1]
        bins=[(10,50),(50,250),(250,1250),(1250,10**9)]; rng=np.random.default_rng(20261229); S=[]
        for lo,hi in bins:
            P=defaultdict(list)
            for w,n in sorted(E):
                if lo<=n<hi: P[K[w][1]].append(w)
            for g in P: rng.shuffle(P[g])
            av={g:len(P[g]) for g in P}; pick=[]
            while len(pick)<50 and any(P.values()):
                for g in ("disease","chemical","anatomy","other"):
                    if P[g] and len(pick)<50: pick.append(dict(word=P[g].pop(),bin=f"{lo}+",group=g))
            S+=pick; print(c,(lo,hi),"available",av,"drawn",len(pick))
        fr=dict(W)
        for q in S: q["freq"]=fr[q["word"]]
        json.dump(dict(seed=20261229,queries=S,original_five=five[c]),open(f"corpus/{c}/queries.json","w"),indent=1)
        print(c,"mapped",len(W),"eligible",len(E),"queries",len(S),[q["word"] for q in S[::17]])
