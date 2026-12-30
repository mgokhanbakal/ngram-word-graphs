"""Weighted SimRank as in networkx (>=2.7) simrank_similarity -> _simrank_similarity_numpy.
Validates against archived top-10 lists."""
import sys, glob, os, xml.etree.ElementTree as ET
import numpy as np

NS = '{http://graphml.graphdrawing.org/xmlns}'

def load_graphml(path):
    root = ET.parse(path).getroot()
    g = root.find(NS + 'graph')
    directed = g.get('edgedefault') == 'directed'
    wkey = None
    for k in root.findall(NS + 'key'):
        if k.get('attr.name') == 'weight' and k.get('for') == 'edge':
            wkey = k.get('id')
    nodes = [n.get('id') for n in g.findall(NS + 'node')]
    idx = {n: i for i, n in enumerate(nodes)}
    A = np.zeros((len(nodes), len(nodes)))
    for e in g.findall(NS + 'edge'):
        w = 1.0
        for d in e.findall(NS + 'data'):
            if d.get('key') == wkey:
                w = float(d.text)
        u, v = idx[e.get('source')], idx[e.get('target')]
        A[u, v] = w
        if not directed:
            A[v, u] = w
    return nodes, idx, A, directed

def simrank(A, c=0.9, max_iter=1000, tol=1e-4):
    A = A.copy()
    s = A.sum(axis=0)
    s[s == 0] = 1
    A /= s
    sim = np.eye(A.shape[0])
    for it in range(max_iter):
        prev = sim
        sim = c * (A.T @ prev @ A)
        np.fill_diagonal(sim, 1.0)
        if np.allclose(prev, sim, atol=tol):
            return sim, it + 1
    return sim, max_iter

if __name__ == '__main__':
    repo = sys.argv[1]
    tests = [
        ('bladder_cancer', 'consolidated_graphs/balanced_threshold/Consolidated_threshold_500_balanced_undirected.graphml',
         'consolidated_graphs/balanced/consolidated_threshold_500_balanced_undirected.txt'),
        ('bladder_cancer', 'consolidated_graphs/balanced_threshold/Consolidated_threshold_250_balanced_directed.graphml',
         'consolidated_graphs/balanced/consolidated_threshold_250_balanced_directed.txt'),
    ]
    for corpus, g, r in tests:
        nodes, idx, A, directed = load_graphml(f'{repo}/data/graphml/{corpus}/{g}')
        sim, its = simrank(A)
        print(g, len(nodes), 'directed' if directed else 'undirected', 'iters', its)
        maxdiff = 0
        for line in open(f'{repo}/results/top10_neighbors/simrank/custom/{corpus}/{r}', encoding='utf-8'):
            parts = line.rstrip('\n').split('\t')
            q = parts[0]
            for p in parts[1:]:
                w, sc = p.rsplit(', ', 1)
                maxdiff = max(maxdiff, abs(sim[idx[q], idx[w]] - float(sc)))
        print('  max |diff| vs archived:', maxdiff)
