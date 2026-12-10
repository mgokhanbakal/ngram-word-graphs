"""Rebuild a word graph from the released n-gram frequency tables (Algorithm 2 of the paper).

Each retained n-gram (count >= threshold of its order) contributes its n-1 adjacent word pairs
as directed edges; the weight of an edge is the number of retained n-gram positions in which
the pair occurs. The undirected graph is the symmetrization of the directed one.

Examples
  # individual bigram graph, t = 100
  python rebuild_graph_from_counts.py bladder_cancer --orders 2 --thresholds 100 --out bigram_t100
  # cumulative variable-threshold graph {2,3,4} with thresholds 500/250/100
  python rebuild_graph_from_counts.py leukemia --orders 2 3 4 --thresholds 500 250 100 --out cum_var_234
  # compare with a released GraphML file
  python rebuild_graph_from_counts.py bladder_cancer --orders 2 --thresholds 100 \
      --compare ../data/graphml/bladder_cancer/individual_graphs/bigram/Threshold_100_directed.graphml
"""
import argparse, gzip, os
from collections import Counter
import networkx as nx

ORDER_NAME = {2: "bigram", 3: "trigram", 4: "fourgram", 5: "fivegram"}
HERE = os.path.dirname(os.path.abspath(__file__))
COUNTS = os.path.join(HERE, "..", "data", "ngram_counts")


def read_counts(corpus, order, threshold):
    fn = os.path.join(COUNTS, f"{corpus}_{ORDER_NAME[order]}_min50.tsv.gz")
    with gzip.open(fn, "rt", encoding="utf-8") as f:
        next(f)
        for line in f:
            gram, count = line.rstrip("\n").split("\t")
            if int(count) >= threshold:
                yield tuple(gram.split(" "))


def build(corpus, orders, thresholds):
    if min(thresholds) < 50:
        raise ValueError("the released tables contain n-grams with count >= 50 only")
    weights = Counter()
    for n, t in zip(orders, thresholds):
        for g in read_counts(corpus, n, t):
            for i in range(len(g) - 1):
                weights[(g[i], g[i + 1])] += 1
    dg = nx.DiGraph()
    for (u, v), w in weights.items():
        dg.add_edge(u, v, weight=w)
    ug = nx.Graph()
    for (u, v), w in weights.items():
        if ug.has_edge(u, v):
            ug[u][v]["weight"] += w
        else:
            ug.add_edge(u, v, weight=w)
    return dg, ug


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", choices=["bladder_cancer", "leukemia"])
    ap.add_argument("--orders", type=int, nargs="+", required=True)
    ap.add_argument("--thresholds", type=int, nargs="+", required=True)
    ap.add_argument("--out", help="prefix for <out>_directed.graphml and <out>_undirected.graphml")
    ap.add_argument("--compare", help="released GraphML file to compare node and edge sets with")
    a = ap.parse_args()
    if len(a.thresholds) == 1:
        a.thresholds = a.thresholds * len(a.orders)
    dg, ug = build(a.corpus, a.orders, a.thresholds)
    print(f"directed: {dg.number_of_nodes()} nodes, {dg.number_of_edges()} edges; "
          f"undirected: {ug.number_of_edges()} edges")
    if a.out:
        nx.write_graphml(dg, a.out + "_directed.graphml")
        nx.write_graphml(ug, a.out + "_undirected.graphml")
    if a.compare:
        ref = nx.read_graphml(a.compare)
        mine = dg if ref.is_directed() else ug
        same_nodes = set(ref.nodes()) == set(mine.nodes())
        if ref.is_directed():
            same_edges = set(ref.edges()) == set(mine.edges())
        else:
            same_edges = {frozenset(e) for e in ref.edges()} == {frozenset(e) for e in mine.edges()}
        print(f"compare with {os.path.basename(a.compare)}: same nodes={same_nodes}, same edges={same_edges}")


if __name__ == "__main__":
    main()
