# N-gram-based word graphs for biomedical text

Code and data for the article

> G. Bakal, O. Abar, K. Hejja. *N-Gram-Based Text-to-Graph Transformation for Contextual Representation in Biomedical Text Mining.* Information Sciences (under revision).

Frequency-filtered n-grams (bigrams to five-grams) extracted from PubMed abstracts are turned into word graphs: words are nodes, and adjacent words inside retained n-grams are joined by directed or undirected edges. Word similarity is computed on the graphs with SimRank and Node2Vec and compared with Word2Vec trained on the same preprocessed text.

The repository has two parts:

1. **Main experiments** (`experiments/`, `data/new_corpora/`, `results/round2/`): two new PubMed corpora (245,000 leukemia and 61,516 bladder cancer abstracts), eight graph types, evaluation against MeSH and expert ratings, ten seeds. All conclusions of the article are based on this part.
2. **Exploratory experiments of the earlier version** (`src/`, `data/ngram_counts/`, `data/graphml/`, the other files in `results/`): original corpora, reported in the Supplementary Material.

> **Correction.** Up to commit `32609e6`, the undirected graphs in `data/graphml/` had wrong weights for all word pairs that occur in both directions (53,630 pairs summed over 78 of the 82 graphs): one direction overwrote the other instead of being added. The graphs are now corrected (`experiments/fix_undirected.py`). The neighbor lists in `results/top10_neighbors/`, the per-configuration overlaps and the benchmark correlations for undirected graphs were computed with the **uncorrected** weights and are kept as a record of what was reported. `results/round2/impact_*.jsonl` shows the influence of the error. Directed graphs were not affected.

## Main experiments

| Path | Content |
|---|---|
| `experiments/ANALYSIS_PLAN.md` | plan fixed before the main results, with change log |
| `experiments/*.py`, `requirements.txt` | retrieval, preprocessing, n-gram counting, graphs, models, evaluation, cost, checks (Python 3.12) |
| `data/new_corpora/<corpus>/` | PMIDs, query and date (`query.json`), n-grams with count >= 10, query words (`queries.json`), edge lists of the window graphs G7 and G8, top-10 neighbors and benchmark scores of every run |
| `data/new_corpora/mesh_words.json` | MeSH descriptors and tree nodes per word, derived from MeSH 2026 (courtesy of the U.S. National Library of Medicine) |
| `results/round2/` | result tables, paired tests, seed stability, cost, weight audit |

Order of the scripts, run inside `experiments/` with `<corpus>` = `leukemia` or `bladder_cancer`: `fetch_corpus.py`, `preprocess.py`, `ngrams.py`, `queries.py`, `run.py <corpus> main|sens|w2v|bwv <threads>`, `evaluate.py <corpus>`, `cost.py`. All settings and seeds (1-10) are in `run.py` and `models.py`.

Not included, because we may not or cannot redistribute them: abstract texts (retrieve them with the PMIDs), the UMNSRS and MayoSRS files (put the three CSV files into `experiments/external/`), BioWordVec (`BioWordVec_PubMed_MIMICIII_d200.vec.bin`, same folder), MeSH (`desc2026.gz`, same folder), and the trained embedding matrices (size). SimRank often gives equal scores; the released top-10 lists break ties by word index, while the article reports expected values over tied words. Training uses several threads, so a seed does not give bit-identical vectors.

## Exploratory experiments of the earlier version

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
                            verified to reproduce the node sets, edge sets and edge weights of the directed graphs;
                            the undirected graphs follow the same definition since the correction
data/
  ngram_counts/             n-gram frequency tables per corpus (gzip TSV: n-gram, count);
                            unigrams complete, bigrams to five-grams with count >= 50 (lowest threshold);
                            SUMMARY.tsv gives total and distinct counts of every order (Table 3 of the paper)
  graphml/                  all 164 graphs (82 per corpus), GraphML format; undirected weights corrected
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

## Original corpora (exploratory experiments)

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
