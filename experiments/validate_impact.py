import sys,numpy as np, xml.etree.ElementTree as ET
sys.path.insert(0,".")
from weight_impact import *
for c,rel,arch in [("bladder_cancer","consolidated_graphs/balanced_threshold/Consolidated_threshold_500_balanced","consolidated_graphs/balanced/consolidated_threshold_500_balanced_undirected.txt"),
                   ("bladder_cancer","consolidated_graphs/imbalanced_threshold/Consolidated_500_to_50_imbalanced","consolidated_graphs/imbalanced/consolidated_threshold_500_to_50_imbalanced_undirected.txt")]:
    f=f"../data/graphml/{c}/{rel}_undirected.graphml"; g=load(f); d=load(f.replace("undirected","directed"))
    nodes=[n.get("id") for n in ET.parse(f).getroot().iter("{http://graphml.graphdrawing.org/xmlns}node")]; idx={n:i for i,n in enumerate(nodes)}
    fix={(a,b):(d.get((a,b),0)+(d.get((b,a),0) if a!=b else 0)) for (a,b) in g}
    A0,A1=matrix(g,idx),matrix(fix,idx); S0,S1=simrank(A0),simrank(A1); a,_=top(S0); b,_=top(S1); m=0
    for l in open("ngram-word-graphs/results/top10_neighbors/simrank/custom/"+c+"/"+arch,encoding="utf-8"):
        p=l.rstrip("\n").split("\t"); q=p[0]
        for x in p[1:]:
            w,s=x.rsplit(", ",1); m=max(m,abs(S0[idx[q],idx[w]]-float(s)))
        i=idx[q]; print(q,"deg",(A0[i]>0).sum(),"| stored:",[nodes[j] for j in a[i]],round(S0[i,a[i][0]],3),round(S0[i,a[i][9]],3),"| fixed:",[nodes[j] for j in b[i]],round(S1[i,b[i][0]],3),round(S1[i,b[i][9]],3))
    print(rel.split("/")[-1],"max diff vs archived scores",m)
    ch=[(a_,b_,g[(a_,b_)],fix[(a_,b_)]) for (a_,b_) in g if g[(a_,b_)]!=fix[(a_,b_)]]; print(ch)
