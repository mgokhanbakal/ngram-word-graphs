"""Item 8: writes corrected copies of the 82 undirected round-1 graphs (weight{u,v}=w(u,v)+w(v,u) from the directed sibling) and re-verifies them. Originals are not touched."""
import glob,os,re
from audit_weights import load
SRC="../data/graphml/"; DST="corrected_graphml/"
E=re.compile(r'(<edge source="([^"]*)" target="([^"]*)">\s*<data key="d0">)(\d+)(</data>)')
tot=chg=bad=0; fs=sorted(glob.glob(SRC+"**/*undirected.graphml",recursive=True)); assert len(fs)==82
for f in fs:
    d=load(f.replace("undirected","directed")); s=open(f,encoding="utf-8").read(); n=[0,0]
    def r(m):
        a,b=m[2],m[3]; w=int(d.get((a,b),0)+(d.get((b,a),0) if a!=b else 0)); n[0]+=1; n[1]+=w!=int(m[4]); return m[1]+str(w)+m[5]
    t=E.sub(r,s); o=DST+os.path.relpath(f,SRC).replace("\\","/"); os.makedirs(os.path.dirname(o),exist_ok=True); open(o,"w",encoding="utf-8",newline="\n").write(t)
    g0,g=load(f),load(o); assert n[0]==len(g) and list(g0)==list(g); bad+=sum(w!=d.get((a,b),0)+(d.get((b,a),0) if a!=b else 0) for (a,b),w in g.items()); bad+=sum(g.values())!=sum(d.values()); tot+=n[0]; chg+=n[1]
print("graphs",len(fs),"edges",tot,"changed",chg,"wrong after correction",bad)
