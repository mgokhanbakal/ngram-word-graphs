import gzip, re, sys
from collections import Counter
G="../data/graphml/"; O=["bigram","trigram","fourgram","fivegram"]
def expected(c, orders, t):
    w=Counter()
    for o in orders:
        for l in list(gzip.open(f"ngram-word-graphs/data/ngram_counts/{c}_{o}_min50.tsv.gz","rt",encoding="utf-8"))[1:]:
            g,n=l.rstrip("\n").split("\t")
            if int(n)>=t:
                g=g.split(" ")
                for p in zip(g,g[1:]): w[p]+=1
    return w
import xml.etree.ElementTree as ET
NS="{http://graphml.graphdrawing.org/xmlns}"
for c in ("bladder_cancer","leukemia"):
  for name,orders,t in [("individual_graphs/bigram/Threshold_50",O[:1],50),("consolidated_graphs/balanced_threshold/Consolidated_threshold_50_balanced",O,50),
                 ("cumulative_graphs/balanced_threshold/Cumulative_bigram_trigram_threshold_50_balanced",O[:2],50),("cumulative_graphs/balanced_threshold/Cumulative_bigram_trigram_fourgram_fivegram_threshold_100_balanced",O,100)]:
    w=expected(c,orders,t)
    for d in ("directed","undirected"):
        r=ET.parse(f"{G}{c}/{name}_{d}.graphml").getroot(); es=list(r.iter(NS+"edge"))
        key=[k.get("id") for k in r.iter(NS+"key") if k.get("attr.name")=="weight"][0]
        ok=tot=recok=rec=0; seen=set()
        for e in es:
            a,b=e.get("source"),e.get("target"); s=float(next(x.text for x in e.findall(NS+"data") if x.get("key")==key))
            seen.add((a,b) if d=="directed" else frozenset((a,b)))
            exp=w[(a,b)] if d=="directed" or a==b else w[(a,b)]+w[(b,a)]
            tot+=1; ok+=s==exp
            if d=="undirected" and a!=b and w[(a,b)] and w[(b,a)]: rec+=1; recok+=s==exp
        print(c,name.split("/")[-1],d,"edges",tot,"unique",len(seen),"correct",ok,f"{ok/tot:.4f}","| reciprocal",rec,"correct",recok)
