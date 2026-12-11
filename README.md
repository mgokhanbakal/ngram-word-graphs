# N-gram-based word graphs for biomedical text

Code and data for the article

> G. Bakal, O. Abar, K. Hejja. *N-Gram-Based Text-to-Graph Transformation for Contextual Representation in Biomedical Text Mining.* Information Sciences (under revision).

Frequency-filtered n-grams (bigrams to five-grams) extracted from PubMed abstracts are turned into word graphs: words are nodes, and adjacent words inside retained n-grams are joined by directed or undirected edges. Word similarity is computed on the graphs with SimRank and Node2Vec and compared with Word2Vec trained on the same preprocessed text.

## Contents

```
src/
  graph_generator.py        graph construction (consolidated, cumulative, individual graphs; GraphML export),
                            SimRank, Node2Vec and Word2Vec training, top-k neighbor extraction
  evaluation.py             top-k neighbor lists of the query words for SimRank, Word2Vec and Node2Vec
  compare_neighbor_lists.py pooling of top-10 lists and shared-neighbor counts between model families
  per_configuration_overlap.py  per-configuration SimRank-Node2Vec overlap@10 and Node2Vec repeatability
                            on identical graphs, computed from results/top10_neighbors (no retraining)
  benchmark_coverage_check.py  coverage of the UMNSRS and MayoSRS expert benchmarks in the graphs and
                            Spearman correlation of SimRank with the expert ratings (benchmark files not
                            included; download from doi:10.13020/D6CX04 and pass --benchmarks)
  rebuild_graph_from_counts.py  rebuilds any graph of the paper from data/ngram_counts (Algorithm 2);
                            verified to reproduce the node sets, edge sets and edge weights of the released graphs
data/
  ngram_counts/             n-gram frequency tables per corpus (gzip TSV: n-gram, count);
                            unigrams complete, bigrams to five-grams with count >= 50 (lowest threshold);
                            SUMMARY.tsv gives total and distinct counts of every order (Table 3 of the paper)
  graphml/                  all 164 graphs (82 per corpus) described in the paper, GraphML format
results/
  top10_neighbors/          top-10 neighbor lists of the query words
    simrank/                SimRank, all 82 graphs per corpus
    node2vec/               Node2Vec, 42 graphs per corpus x 5 Skip-gram windows
  per_configuration_overlap.tsv  output of per_configuration_overlap.py (one row per configuration,
                            Node2Vec window and query word)
  benchmark_coverage.tsv    output of benchmark_coverage_check.py: benchmark pairs that are single words,
                            occur in the corpus, and are nodes of the threshold-50 graph
  benchmark_correlation.tsv SimRank-vs-expert Spearman correlations (95% bootstrap interval, permutation p)
  benchmark_pairs.tsv       covered benchmark pairs with mean expert rating and SimRank score
```

### Naming used in folders and file names

| File/folder name | Term in the paper |
|---|---|
| `balanced`, `balanced_threshold` | uniform-threshold configuration (same threshold for all n-gram orders) |
| `imbalanced`, `imbalanced_threshold`, `500_to_50` | variable-threshold configuration, thresholds 500/250/100/50 for bigrams/trigrams/four-grams/five-grams |
| `consolidated_graphs` | consolidated scenario, all orders 2-5 in one graph |
| `cumulative_graphs`, `bigram_trigram_...` | cumulative scenario, orders added one at a time |
| `individual_graphs/<order>` | individual scenario, one n-gram order |
| `threshold_<t>`, `Threshold_<t>` | frequency threshold t in {50, 100, 250, 500} |
| `directed` / `undirected` | edge directionality |
| `windowSize_<w>` | Node2Vec Skip-gram window w in {2, 3, 4, 5, 10} |

Every edge has an integer attribute `weight`: the number of retained n-gram positions in which the two words are adjacent (Section 4.2 of the paper).

### Neighbor-list format

One line per query word, tab-separated: the query word, then ten entries `neighbor, score` (SimRank score or cosine similarity).

## Corpora

PubMed abstracts retrieved with the NCBI E-utilities for the queries `leukemia` and `bladder cancer` (English only; records without an abstract, duplicate PMIDs and records returned by both queries removed): 226,552 Leukemia and 46,176 Bladder Cancer abstracts. The abstracts are not redistributed, and the PMID lists of the retrieved records were not preserved, so the corpora cannot be re-created exactly (PubMed changes over time). The n-gram frequency tables in `data/ngram_counts/` are derived from the archived n-gram objects of the original corpora and determine every graph: an n-gram of order n >= 2 is retained at threshold t if its count is at least t, and each retained n-gram contributes its n-1 adjacent word pairs as edges (Algorithm 2 of the paper).

## Requirements

Python 3.8 with the package versions in `requirements.txt` (gensim 3.8 is required: the code uses the gensim 3 API, e.g. `iter=` for the number of epochs). The experiments were run in early 2022; exact minor versions of NLTK, NetworkX and node2vec were not recorded, so `requirements.txt` gives the ranges available at that time. `src/rebuild_graph_from_counts.py` needs only NetworkX.

```
pip install -r requirements.txt
python -m nltk.downloader punkt stopwords wordnet averaged_perceptron_tagger
```

## Running the code

The scripts were written as research scripts: each step is selected by editing the variables and the order of calls in the `__main__` part of the file (corpus name, scenario, threshold scheme). Paths are set with two environment variables:

* `NGRAM_GRAPH_DATA_DIR`: folder that contains `n-gram_objects/`, `graphML_files/`, `node2vec_models/` and the result folders (default: current folder)
* `NGRAM_GRAPH_CORPUS_DIR`: folder with the preprocessed corpus and the PMID lists (default: `./corpus/`)

Settings used in the paper: SimRank with the NetworkX defaults (C = 0.9, tolerance 1e-4, at most 1000 iterations); Word2Vec CBOW and Skip-gram with windows 2, 3, 4, 5, 10, dimension 100, min_count 2, 10 epochs, 6 workers; Node2Vec with the `node2vec` package defaults (p = q = 1), dimension 100, min_count 2, 10 epochs, 6 workers, Skip-gram windows 2, 3, 4, 5, 10.

## License

Code (`src/`): MIT License (`LICENSE`). Data and results (`data/`, `results/`): CC BY 4.0 (`LICENSE-DATA`).

## Citation

If you use this code or data, please cite the article above (full reference to be added on publication).
