"""Per-configuration agreement and Node2Vec repeatability from the archived top-10 lists.

No model is retrained: the script only reads results/top10_neighbors/.

1. Per-configuration SimRank-Node2Vec agreement.
   For every graph with archived SimRank and Node2Vec lists (consolidated uniform-threshold,
   consolidated variable-threshold and cumulative uniform-threshold graphs; both directions),
   overlap@10(q) = |N_SimRank(q) & N_Node2Vec(q)| / 10 is computed for every query word q and every
   Node2Vec window size (2, 3, 4, 5, 10).

2. Node2Vec repeatability.
   By Proposition 1, the consolidated uniform-threshold graph at threshold t and the cumulative
   bigram-to-five-gram graph at the same t are identical (same edges and same weights; checked on the
   GraphML files). Node2Vec was trained on each of them separately without a fixed seed, so the
   overlap@10 of the two runs measures run-to-run variability. The SimRank lists of the two graphs are
   identical, as expected for a deterministic method.

Output: results/per_configuration_overlap.tsv (one row per configuration, window and query word)
and a summary printed to stdout.

Usage:  python src/per_configuration_overlap.py
"""
import os
import statistics as st

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
R = os.path.join(ROOT, "results", "top10_neighbors")
OUT = os.path.join(ROOT, "results", "per_configuration_overlap.tsv")
QUERIES = {"bladder_cancer": ["cancer", "bladder", "patient", "tumour", "disease"],
           "leukemia": ["cancer", "leukemia", "patient", "blood", "disease"]}
WINDOWS = [2, 3, 4, 5, 10]
THRESHOLDS = [50, 100, 250, 500]
ORDERS = ["bigram", "bigram_trigram", "bigram_trigram_fourgram", "bigram_trigram_fourgram_fivegram"]
LABEL = {"bigram": "2", "bigram_trigram": "2-3", "bigram_trigram_fourgram": "2-4",
         "bigram_trigram_fourgram_fivegram": "2-5"}


def load(fn):
    """Read a top-10 file: query<TAB>neighbor,score<TAB>... ; returns {query: [neighbors]}."""
    lists = {}
    with open(fn, encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if parts[0]:
                lists[parts[0]] = [x.split(",")[0].strip() for x in parts[1:] if x.strip()][:10]
    return lists


def overlap(a, b):
    return len(set(a) & set(b)) / 10


def configurations(corpus):
    sr = os.path.join(R, "simrank", "custom", corpus)
    nv = os.path.join(R, "node2vec", "custom", corpus)
    for d in ["directed", "undirected"]:
        for t in THRESHOLDS:
            yield ("consolidated_uniform", "2-5", t, d,
                   f"{sr}/consolidated_graphs/balanced/consolidated_threshold_{t}_balanced_{d}.txt",
                   f"{nv}/consolidated/balanced/consolidated_threshold_{t}_balanced_{d}_windowSize_{{w}}.txt")
            for o in ORDERS:
                yield ("cumulative_uniform", LABEL[o], t, d,
                       f"{sr}/cumulative_graphs/balanced/{o}_threshold_{t}_balanced_{d}.txt",
                       f"{nv}/cumulative/balanced/cumulative_{o}_balanced_threshold_{t}_{d}_windowSize_{{w}}.txt")
        yield ("consolidated_variable", "2-5", "500/250/100/50", d,
               f"{sr}/consolidated_graphs/imbalanced/consolidated_threshold_500_to_50_imbalanced_{d}.txt",
               f"{nv}/consolidated/imbalanced/consolidated_imbalanced_{d}_windowSize_{{w}}.txt")


def main():
    rows = []
    for corpus, queries in QUERIES.items():
        for scen, orders, t, d, sfn, nfmt in configurations(corpus):
            s = load(sfn)
            for w in WINDOWS:
                n = load(nfmt.format(w=w))
                for q in queries:
                    if s.get(q) and n.get(q):
                        rows.append(("simrank_vs_node2vec", corpus, scen, orders, t, d, w, q, overlap(s[q], n[q])))
        # Node2Vec repeatability on identical graphs
        nv = os.path.join(R, "node2vec", "custom", corpus)
        for d in ["directed", "undirected"]:
            for t in THRESHOLDS:
                for w in WINDOWS:
                    a = load(f"{nv}/consolidated/balanced/consolidated_threshold_{t}_balanced_{d}_windowSize_{w}.txt")
                    b = load(f"{nv}/cumulative/balanced/cumulative_bigram_trigram_fourgram_fivegram_balanced_threshold_{t}_{d}_windowSize_{w}.txt")
                    for q in queries:
                        if a.get(q) and b.get(q):
                            rows.append(("node2vec_repeat", corpus, "consolidated_uniform_vs_cumulative_2-5", "2-5",
                                         t, d, w, q, overlap(a[q], b[q])))
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        f.write("comparison\tcorpus\tscenario\torders\tthreshold\tdirection\twindow\tquery\toverlap_at_10\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r[:-1]) + f"\t{r[-1]:.1f}\n")

    def summary(sel):
        vals = [r[-1] for r in sel]
        perq = {}
        for r in sel:
            perq.setdefault(r[7], []).append(r[-1])
        qmeans = [st.mean(v) for v in perq.values()]
        return st.mean(vals), st.pstdev(qmeans), min(qmeans), max(qmeans), len(vals)

    print("comparison\tcorpus\tdirection\tscenario\torders\tmean\tsd_over_queries\tmin_query\tmax_query\tn")
    groups = [("consolidated_uniform", "2-5"), ("cumulative_uniform", "2"), ("cumulative_uniform", "2-3"),
              ("cumulative_uniform", "2-4"), ("cumulative_uniform", "2-5"), ("consolidated_variable", "2-5")]
    for corpus in QUERIES:
        for d in ["directed", "undirected"]:
            for scen, o in groups:
                sel = [r for r in rows if r[0] == "simrank_vs_node2vec" and r[1] == corpus and r[5] == d
                       and r[2] == scen and r[3] == o]
                print("simrank_vs_node2vec\t%s\t%s\t%s\t%s\t%.3f\t%.3f\t%.3f\t%.3f\t%d" % ((corpus, d, scen, o) + summary(sel)))
            sel = [r for r in rows if r[0] == "node2vec_repeat" and r[1] == corpus and r[5] == d]
            print("node2vec_repeat\t%s\t%s\tidentical graphs\t2-5\t%.3f\t%.3f\t%.3f\t%.3f\t%d" % ((corpus, d) + summary(sel)))
        for comp in ["simrank_vs_node2vec", "node2vec_repeat"]:
            sel = [r for r in rows if r[0] == comp and r[1] == corpus]
            print("%s\t%s\tall\tall\tall\t%.3f\t%.3f\t%.3f\t%.3f\t%d" % ((comp, corpus) + summary(sel)))


if __name__ == "__main__":
    main()
