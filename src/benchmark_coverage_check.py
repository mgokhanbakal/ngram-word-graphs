"""Expert-benchmark coverage check (UMNSRS, MayoSRS) for the released graphs.

The benchmark files are not redistributed here. Download them from the University of Minnesota
Data Repository (doi:10.13020/D6CX04): UMNSRS_similarity.csv, UMNSRS_relatedness.csv, MayoSRS.csv,
and pass their folder with --benchmarks.

For each benchmark and corpus the script reports
  * how many term pairs consist of two single words,
  * for how many of them both words occur in the corpus (unigram table) and with frequency >= 50,
  * for how many both words are nodes of a graph,
and, for graphs with at least 5 covered pairs, the Spearman correlation between SimRank scores
and the mean expert ratings, with a 95% bootstrap interval and a permutation p-value.

SimRank is computed with NumPy exactly as networkx.simrank_similarity (decay 0.9, tolerance 1e-4,
at most 1000 iterations, column-normalized weighted adjacency); this reproduces the archived
SimRank scores in results/top10_neighbors/simrank to about 1e-16, so networkx is not needed.
Terms are lower-cased; a trailing plural "s" is removed if only the singular form is a node.

Output: results/benchmark_coverage.tsv (coverage), results/benchmark_correlation.tsv
(correlations), results/benchmark_pairs.tsv (covered pairs with ratings and SimRank scores).

Usage:  python src/benchmark_coverage_check.py --benchmarks PATH/TO/CSV_FOLDER
Runtime: about 10 minutes per Leukemia threshold-50 graph (7,748 nodes); about 2 GB of RAM.
"""
import argparse
import csv
import gzip
import os
import xml.etree.ElementTree as ET

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
GDIR = os.path.join(ROOT, "data", "graphml")
NDIR = os.path.join(ROOT, "data", "ngram_counts")
RES = os.path.join(ROOT, "results")
NS = "{http://graphml.graphdrawing.org/xmlns}"
CORPORA = ["bladder_cancer", "leukemia"]
BENCH = [("UMNSRS-similarity", "UMNSRS_similarity.csv", "Term1", "Term2"),
         ("UMNSRS-relatedness", "UMNSRS_relatedness.csv", "Term1", "Term2"),
         ("MayoSRS", "MayoSRS.csv", "TERM1", "TERM2")]
GRAPHS = [f"consolidated_graphs/balanced_threshold/Consolidated_threshold_{t}_balanced_{d}.graphml"
          for t in (50, 100) for d in ("undirected", "directed")]
rng = np.random.default_rng(0)


def load_bench(folder):
    out = {}
    for name, fn, c1, c2 in BENCH:
        with open(os.path.join(folder, fn), encoding="utf-8-sig") as f:
            out[name] = [(r[c1].strip().lower(), r[c2].strip().lower(), float(r["Mean"]))
                         for r in csv.DictReader(f)]
    return out


def load_graphml(path):
    root = ET.parse(path).getroot()
    g = root.find(NS + "graph")
    directed = g.get("edgedefault") == "directed"
    wkey = next((k.get("id") for k in root.findall(NS + "key")
                 if k.get("attr.name") == "weight" and k.get("for") == "edge"), None)
    nodes = [n.get("id") for n in g.findall(NS + "node")]
    idx = {n: i for i, n in enumerate(nodes)}
    A = np.zeros((len(nodes), len(nodes)))
    for e in g.findall(NS + "edge"):
        w = 1.0
        for d in e.findall(NS + "data"):
            if d.get("key") == wkey:
                w = float(d.text)
        u, v = idx[e.get("source")], idx[e.get("target")]
        A[u, v] = w
        if not directed:
            A[v, u] = w
    return idx, A


def simrank(A, c=0.9, max_iter=1000, tol=1e-4):
    """Same iteration as networkx _simrank_similarity_numpy."""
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


def match(term, vocab):
    if " " in term or "-" in term:
        return None
    if term in vocab:
        return term
    if term.endswith("s") and term[:-1] in vocab:
        return term[:-1]
    return None


def rank(x):
    x = np.asarray(x, float)
    r = np.empty(len(x))
    r[np.argsort(x, kind="mergesort")] = np.arange(len(x))
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def boot_ci(a, b, n=2000):
    a, b = np.asarray(a), np.asarray(b)
    vals = [v for v in (spearman(a[i], b[i]) for i in (rng.integers(0, len(a), len(a)) for _ in range(n)))
            if not np.isnan(v)]
    return np.percentile(vals, [2.5, 97.5]) if vals else (float("nan"),) * 2


def perm_p(a, b, n=5000):
    obs = spearman(a, b)
    b = np.asarray(b)
    hits = sum(abs(spearman(a, rng.permutation(b))) >= abs(obs) - 1e-12 for _ in range(n))
    return (hits + 1) / (n + 1)


def unigrams(corpus):
    U = {}
    with gzip.open(os.path.join(NDIR, f"{corpus}_unigram.tsv.gz"), "rt", encoding="utf-8") as f:
        next(f)
        for line in f:
            w, c = line.rstrip("\n").rsplit("\t", 1)
            U[w] = int(c)
    return U


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmarks", required=True, help="folder with the three benchmark CSV files")
    B = load_bench(ap.parse_args().benchmarks)
    cov_rows, cor_rows, pair_rows = [], [], []
    for corpus in CORPORA:
        U = unigrams(corpus)
        for gi, g in enumerate(GRAPHS):
            idx, A = load_graphml(os.path.join(GDIR, corpus, g))
            covered = {name: [(match(a, idx), match(b, idx), s, a, b) for a, b, s in pairs]
                       for name, pairs in B.items()}
            covered = {k: [c for c in v if c[0] and c[1] and c[0] != c[1]] for k, v in covered.items()}
            gname = os.path.basename(g)[:-8]
            if gi == 0:  # corpus-level coverage, reported once per corpus
                for name, pairs in B.items():
                    single = [(a, b) for a, b, _ in pairs if match(a, {a}) and match(b, {b})]
                    inc = [(match(a, U), match(b, U)) for a, b in single]
                    inc = [p for p in inc if p[0] and p[1]]
                    cov_rows.append([corpus, name, len(pairs), len(single), len(inc),
                                     sum(min(U[x], U[y]) >= 50 for x, y in inc), len(covered[name]), gname])
            if max(len(v) for v in covered.values()) < 5:
                for name, v in covered.items():
                    cor_rows.append([corpus, gname, name, len(v), "", "", "", "", ""])
                continue
            S, its = simrank(A)
            for name, v in covered.items():
                if len(v) < 5:
                    cor_rows.append([corpus, gname, name, len(v), its, "", "", "", ""])
                    continue
                human = [c[2] for c in v]
                sr = [float(S[idx[c[0]], idx[c[1]]]) for c in v]
                lo, hi = boot_ci(human, sr)
                cor_rows.append([corpus, gname, name, len(v), its, f"{spearman(human, sr):.3f}",
                                 f"{lo:.3f}", f"{hi:.3f}", f"{perm_p(human, sr):.4f}"])
                pair_rows += [[corpus, gname, name, c[3], c[4], c[2], f"{x:.6f}"] for c, x in zip(v, sr)]
                print("\t".join(map(str, cor_rows[-1])), flush=True)
            del S
    for fn, head, rows in [
        ("benchmark_coverage.tsv", ["corpus", "benchmark", "pairs", "single_word_pairs", "both_in_corpus",
                                    "both_freq_ge_50", "both_nodes_of_graph", "graph"], cov_rows),
        ("benchmark_correlation.tsv", ["corpus", "graph", "benchmark", "covered_pairs", "simrank_iterations",
                                       "spearman_rho", "ci95_low", "ci95_high", "p_permutation"], cor_rows),
        ("benchmark_pairs.tsv", ["corpus", "graph", "benchmark", "term1", "term2", "mean_rating",
                                 "simrank"], pair_rows)]:
        with open(os.path.join(RES, fn), "w", encoding="utf-8", newline="") as f:
            f.write("\t".join(head) + "\n")
            f.writelines("\t".join(map(str, r)) + "\n" for r in rows)


if __name__ == "__main__":
    main()
