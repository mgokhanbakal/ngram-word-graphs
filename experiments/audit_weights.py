"""Item 8: compare stored undirected weights with w(u,v)+w(v,u) from the sibling directed graph."""
import glob, sys, csv, re
import xml.etree.ElementTree as ET
from multiprocessing import Pool
NS = "{http://graphml.graphdrawing.org/xmlns}"
def load(fn):
    r = ET.parse(fn).getroot()
    wk = [k.get("id") for k in r.iter(NS+"key") if k.get("attr.name") == "weight"]
    e = {}
    for x in r.iter(NS+"edge"):
        w = [float(d.text) for d in x.findall(NS+"data") if d.get("key") in wk]
        e[(x.get("source"), x.get("target"))] = w[0] if w else None
    return e
def audit(u):
    d = load(re.sub("undirected.graphml$", "directed.graphml", u)); g = load(u)
    rec = bad = one = none = other = badnon = 0
    for (a, b), w in g.items():
        x, y = d.get((a, b)), d.get((b, a))
        if w is None: none += 1; continue
        if a != b and x is not None and y is not None:
            rec += 1
            if w != x + y:
                bad += 1; one += w in (x, y); other += w not in (x, y)
        else: badnon += w != (x if x is not None else y)
    return [u.replace("\\", "/").split("graphml/")[1], len(g), rec, bad, one, other, badnon, none]
if __name__ == "__main__":
    fs = sorted(glob.glob("../data/graphml/**/*undirected.graphml", recursive=True))
    with Pool(6) as p: rows = p.map(audit, fs, chunksize=1)
    with open("weight_audit.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t"); w.writerow("graph edges reciprocal wrong equals_one_direction other_wrong wrong_nonreciprocal no_weight".split()); w.writerows(rows)
    for r in rows: print(*r)
    for c in ("bladder", "leukemia"):
        s = [r for r in rows if r[0].startswith(c)]
        print(c, "graphs", len(s), "affected", sum(r[3] > 0 for r in s), "edges/recip/wrong/one/other/nonrec/none", [sum(r[i] for r in s) for i in range(1, 8)])
