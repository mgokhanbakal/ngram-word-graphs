"""Item 8: influence of the correction on SimRank (all undirected graphs) and Node2Vec (selected graphs). usage: impact_all.py corpus simrank|n2v"""
import sys,glob,os,re,json,numpy as np,scipy.sparse as sp,numba
from models import simrank,node2vec
from itertools import combinations,product
from audit_weights import load
import xml.etree.ElementTree as ET
c,mode=sys.argv[1:3]; TH=3; numba.set_num_threads(TH); Q={"bladder_cancer":["cancer","bladder","patient","tumour","disease"],"leukemia":["cancer","leukemia","patient","blood","disease"]}[c]
A="../data/graphml/"+c+"/"; B="corrected_graphml/"+c+"/"
def mat(e,ix):
    r,k,v=[],[],[]
    for (a,b),w in e.items():
        i,j=ix[a],ix[b]; r.append(i);k.append(j);v.append(w)
        if i!=j: r.append(j);k.append(i);v.append(w)
    M=sp.csr_matrix((np.array(v,float),(r,k)),shape=(len(ix),)*2); M.sort_indices(); return M
top=lambda S:np.argsort(-(S-np.eye(len(S),dtype=S.dtype)*10),axis=1,kind="stable")[:,:10]
ov=lambda a,b:np.array([len(set(x)&set(y))/10 for x,y in zip(a.tolist(),b.tolist())])
fs=sorted(glob.glob(A+"**/*undirected.graphml",recursive=True)); seen={}
if mode=="n2v": fs=[f for f in fs if re.search("Consolidated_threshold_50_|Consolidated_500_to_50",f)]
for f in fs:
    g,h=load(f),load(B+os.path.relpath(f,A)); nodes=[n.get("id") for n in ET.parse(f).getroot().iter("{http://graphml.graphdrawing.org/xmlns}node")]; ix={n:i for i,n in enumerate(nodes)}; nm=os.path.relpath(f,A).replace("\\","/"); q=[w for w in Q if w in ix]
    if mode=="simrank":
        o=ov(top(simrank(mat(g,ix))[0]),top(simrank(mat(h,ix))[0])); print(json.dumps(dict(corpus=c,graph=nm,n=len(nodes),changed=sum(g[k]!=h[k] for k in g),mean=float(o.mean()),query={w:float(o[ix[w]]) for w in q})),flush=True)
    else:
        def lists(e):
            L=[]
            for s in (1,2,3):
                E,_,_=node2vec(mat(e,ix),s,TH,f"runs/tmp_impact_{c}.txt"); X=E/np.linalg.norm(E,axis=1,keepdims=True); L.append(top(np.nan_to_num(X@X.T,nan=-1)))
            return L
        a,b=lists(g),lists(h); w=np.mean([ov(x,y) for l in (a,b) for x,y in combinations(l,2)],0); v=np.mean([ov(x,y) for x,y in product(a,b)],0)
        print(json.dumps(dict(corpus=c,graph=nm,n=len(nodes),same_weights=float(w.mean()),stored_vs_corrected=float(v.mean()),query_same={k:round(float(w[ix[k]]),2) for k in q},query_changed={k:round(float(v[ix[k]]),2) for k in q})),flush=True)
