"""Derived facts quoted in the manuscript (graph nesting, coverage, weights). usage: facts.py corpus"""
import sys,json,numpy as np,graphs
from scipy.stats import spearmanr
c=sys.argv[1]; z,V=graphs.load(c); n=len(V); F=z["uni"]; T=F.sum(); q=json.load(open(f"corpus/{c}/queries.json"))["queries"]; ix={w:i for i,w in enumerate(V)}
nd=lambda g:np.unique(np.concatenate(g[:2])); es=lambda g:set((g[0]*n+g[1]).tolist())
print("##",c)
for t in (10,20,50,100,250):
    g=graphs.build(c,"G3",t,False,z,V); g2=graphs.build(c,"G2",t,False,z,V); N=nd(g); d=graphs.build(c,"G3",t,True,z,V); m=set(N.tolist())
    print("G3",t,"V",len(N),"Eund",len(g[0]),"Edir",len(d[0]),"loops",int((g[0]==g[1]).sum()),"density %.2e"%(2*len(g[0])/len(N)/(len(N)-1)),"types%% %.2f tokens%% %.1f"%(100*len(N)/n,100*F[N].sum()/T),"same edges G2",es(g)==es(g2),"rho(wG2,wG3) %.3f"%spearmanr(g2[2],g[2])[0],"w3=max",g[2].max(),"share w3>1 %.3f"%(g[2]>1).mean(),"qcov by bin",[sum(ix[x["word"]] in m for x in q if x["bin"]==b) for b in("10+","50+","250+","1250+")])
    if t<=50:
        th=graphs.var(t)
        for k in (2,3,4,5):
            for D in (False,True):
                a=graphs.positions(z,{o:th[o] for o in range(2,k+1)},n,D); print("  var",t,"orders 2..%d"%k,"dir" if D else "und",len(nd(a)),len(a[0]),end=";")
        print()
        g5=graphs.build(c,"G5",t,False,z,V); g6=graphs.build(c,"G6",t,False,z,V); N5=set(nd(g5).tolist()); g2t=graphs.build(c,"G2",th[2],False,z,V); print("  G5",len(N5),len(g5[0]),"G6 min freq (dir pair)",g6[2].min(),len(nd(g6)),len(g6[0]),"edges of G5 beyond G2(t2):",len(es(g5)-es(g2t)),"shared G5,G6",len(es(g5)&es(g6)),"qcov",[sum(ix[x["word"]] in N5 for x in q if x["bin"]==b) for b in("10+","50+","250+","1250+")])
b=np.load(f"runs/{c}/bench.npz")
for s in("sim","rel","mayo"):
    I=b["name"]==s; print(s,I.sum(),"both in corpus",int(((b["a"][I]>=0)&(b["b"][I]>=0)).sum()))
for k in (2,3,4,5): print(k,"kept>=10",len(z[f"g{k}"]))
