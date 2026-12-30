"""Table 2 preprocessing of one corpus -> corpus/<c>/tokens.npz (tokens, sentence starts, document starts) + vocab.txt.
Whole corpus processed part by part; order = part order (ascending PMID)."""
import sys, gzip, json, re, glob, time, numpy as np, nltk
from nltk import pos_tag; from nltk.stem import WordNetLemmatizer; from nltk.corpus import stopwords
from multiprocessing import Pool
SP=re.compile(r"[/(){}\[\]\|@,;]"); BAD=re.compile(r"[^0-9a-z #+_]"); STOP=set(stopwords.words("english")); L=WordNetLemmatizer(); C={}
def lem(w,t):
    k=(w,t)
    if k not in C: C[k]=L.lemmatize(w,t)
    return C[k]
def prep(ab):
    out=[]
    for s in nltk.sent_tokenize(ab):
        t=[w for w in BAD.sub("",SP.sub(" ",s.lower())).split() if w not in STOP]
        t=[lem(w,g[0].lower()) if g[0].lower() in "arnv" else w for w,g in pos_tag(t)] if t else []
        if t: out.append(t)
    return out
def part(fn):
    r=[]
    for l in gzip.open(fn,"rt",encoding="utf-8"):
        d=json.loads(l)
        if d["abstract"]: r.append(prep(d["abstract"]))
    return r
if __name__=="__main__":
    c=sys.argv[1]; P=int(sys.argv[2]); t0=time.time(); V={}; tok=[]; sent=[0]; doc=[0]; n=0
    fs=sorted(glob.glob(f"corpus/{c}/part_*.jsonl.gz"))
    with Pool(P) as p:
        for k,docs in enumerate(p.imap(part,fs)):
            a=[]
            for d in docs:
                for s in d:
                    a.extend(V.setdefault(w,len(V)) for w in s); n+=len(s); sent.append(n)
                doc.append(len(sent)-1)
            tok.append(np.array(a,dtype=np.int32))
            if k%25==0: print(time.strftime("%H:%M:%S"),c,k,"/",len(fs),flush=True)
    np.savez(f"corpus/{c}/tokens.npz",tokens=np.concatenate(tok),sent=np.array(sent),doc=np.array(doc))
    open(f"corpus/{c}/vocab.txt","w",encoding="utf-8").write("\n".join(V))
    print(c,"documents",len(doc)-1,"sentences",len(sent)-1,"tokens",n,"vocabulary",len(V),"%.0fs"%(time.time()-t0),flush=True)
