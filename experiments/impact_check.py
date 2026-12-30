"""Checks the SimRank impact metric: same-input repeat, share of zero-score fillers, overlap restricted to positive scores."""
import sys,glob,os,json,numpy as np
c=sys.argv[1]; sys.argv=["x",c,"none"]+sys.argv[2:]; src=open("impact_all.py",encoding="utf-8").read().split("fs=sorted(")[0]; exec(src)
def tp(S):
    T=S-np.eye(len(S),dtype=S.dtype)*10; o=np.argsort(-T,axis=1,kind="stable")[:,:10]; return [set(x[T[i,x]>0].tolist()) for i,x in enumerate(o)]
seen={}
for f in sorted(glob.glob(A+"**/*undirected.graphml",recursive=True)):
    g,h=load(f),load(B+os.path.relpath(f,A)); ch=sum(g[k]!=h[k] for k in g); nodes=[n.get("id") for n in ET.parse(f).getroot().iter("{http://graphml.graphdrawing.org/xmlns}node")]
    k=hash((tuple(sorted(g.items())))) 
    if (len(nodes)>3000)!=(len(sys.argv)>3 and sys.argv[3]=="big") or k in seen: continue
    seen[k]=1; ix={n:i for i,n in enumerate(nodes)}
    a,b,r=[tp(simrank(mat(e,ix))[0]) for e in (g,h,g)]
    o=lambda x,y:float(np.mean([len(p&q)/max(len(p),len(q)) for p,q in zip(x,y) if p or q])) if any(x) else None
    print(json.dumps(dict(graph=os.path.relpath(f,A).replace("\\","/")[-62:],n=len(nodes),changed=ch,repeat=o(a,r),corrected=o(a,b),short=sum(len(p)<10 for p in a),query={w:round(len(a[ix[w]]&b[ix[w]])/max(1,len(a[ix[w]])),2) for w in Q if w in ix})),flush=True)
