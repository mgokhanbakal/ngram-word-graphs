# Experiment plan, revision round 2 (INS-D-26-7838)

Draft of 29 December 2026, written **before** any main result was computed. Seen so far: corpus sizes, estimated benchmark coverage, runtimes, and the old SimRank-expert correlations from round 1 (22 and 26 leukemia pairs, none distinguishable from zero). After approval, any change to this plan is logged at the end of this file.

## 1. Questions

1. Do graph-based similarities agree with independent biomedical knowledge? (Reviewer items 1, 7)
2. Do higher-order n-grams add anything beyond a plain frequency-weighted bigram graph? (item 3)
3. How do threshold, coverage, quality and cost trade off? (items 2, 6)
4. How stable are the results across random seeds? (item 5)

## 2. Data

- Two new PubMed corpora, records entered up to 31 March 2022, all PMIDs saved. Same queries, filters and preprocessing rules as Section 3.1 and Table 2.
- They are presented as **new corpora**, not as a reconstruction of the original ones.

## 3. Systems compared

| Code | Graph | Edge weight |
|---|---|---|
| G1 | Bigram (adjacent words), uniform threshold | none (all 1) |
| G2 | Bigram, uniform threshold | bigram frequency (the conventional graph) |
| G3 | **Proposed:** 2- to 5-grams, uniform threshold | retained n-gram positions |
| G4 | **Proposed:** 2- to 5-grams, variable thresholds | none |
| G5 | **Proposed:** 2- to 5-grams, variable thresholds | retained n-gram positions |
| G6 | Bigram, with the threshold chosen to match the edge count of G5 | bigram frequency |
| G7 | Co-occurrence window 5, same words and edge count as G3 | co-occurrence frequency |
| G8 | Co-occurrence window 10, same words and edge count as G3 | co-occurrence frequency |

- An unweighted G3 is identical to G1 (Proposition 1), so it is not run separately.
- G6, G7 and G8 match graph size, so a difference cannot be explained by density alone.
- **Uniform thresholds:** 10, 20, 50, 100, 250. **Variable thresholds:** 10t/5t/2t/t for orders 2/3/4/5, with t = 10, 20, 50 (t = 50 is the setting of the paper).
- **Main setting, fixed now:** undirected graphs, uniform t = 10 and variable t = 10 (100/50/20/10). Directed graphs and the other thresholds are sensitivity analyses.
- **Similarity methods:** SimRank (C = 0.9) and Node2Vec (settings of the paper, window 5).
- **References:** Word2Vec CBOW and Skip-gram on the same corpus (window 5), and BioWordVec as the external biomedical model, always reported separately from the same-corpus models.

## 4. Evaluation

**A. Expert ratings (primary, leukemia).** Spearman correlation with UMNSRS similarity; UMNSRS relatedness and MayoSRS are secondary. Systems are compared on the pairs covered by all of them, and each system's own coverage is reported. The bladder cancer corpus is reported descriptively because fewer than about 30 pairs are expected.

**B. MeSH relevance (primary for bladder cancer, both corpora).** A neighbor is relevant if it and the query word share a MeSH tree node at the second level or deeper (for example C04.588). Metrics: Precision@10 and nDCG@10. Neighbors with no MeSH entry count as not relevant; the share of such neighbors is reported. This is curated knowledge, not expert ratings, and the paper will say so.

**C. Agreement with Word2Vec (exploratory).** Unpooled overlap@10 for every configuration. No pooling and no best-case selection.

**Query words.** 200 per corpus, drawn at random with a fixed seed from words that occur at least 10 times and map to MeSH: 50 from each of four frequency ranges, balanced across diseases, chemicals, anatomy and other concepts as far as available. They are drawn from the whole corpus vocabulary, not from the graphs, so missing words count as uncovered. The original five words per corpus are reported separately.

## 5. Statistics

- 10 seeds for Node2Vec and Word2Vec: mean, standard deviation, 95% confidence interval. SimRank has no randomness.
- MeSH metrics: paired Wilcoxon signed-rank tests over query words, using seed-averaged scores.
- Expert ratings: paired bootstrap over word pairs for differences between correlations.
- Holm correction over the planned comparisons, run separately for SimRank and Node2Vec: **G3 vs G2, G3 vs G1, G5 vs G6, G5 vs G4, G5 vs G3, G3 vs G7, G3 vs G8**.
- Effect sizes are reported for every comparison, significant or not.

## 6. Cost

Graph construction, SimRank, walk generation and training time, and peak memory, for each threshold in the main systems; three repeats on this PC (Intel i7-9750H, 24 GB RAM).

## 7. What we will claim

| Outcome | Claim in the paper |
|---|---|
| G3 beats G2, or G5 beats G6, after correction | Higher-order n-grams give a measurable benefit, with its size and setting |
| No difference | Higher-order n-grams do not improve quality; the contribution is the formal analysis and a controlled comparison |
| Conventional or window graphs are better | We say so plainly and recommend them |

## 8. Results from round 1

- The undirected weight error is corrected and reported openly. The "about 98%" sentence is withdrawn.
- The old pooled tables leave the main text, abstract and highlights. They move to the supplement as exploratory results, with those based on undirected graphs marked as affected by the error.

## 9. Released with the paper

PMIDs, query and date, n-gram tables, graphs, query words, seeds, configurations, scripts, neighbor lists and trained vectors where size allows. Abstract texts are not redistributed.

## Change log

- Approved by G. Bakal on 29 December 2026, before any experiment was run.
- 29 December 2026, details fixed before any result:
  - **Ties:** SimRank often gives equal scores, so P@10 and nDCG@10 are computed as expected values over the order of tied words.
  - **MeSH relevance:** two words also count as related if they name the same MeSH descriptor. Without this, words mapped only to a top-level node (e.g. *cancer*, C04) could never match. A query must have at least one other related word in the corpus vocabulary (frequency 10 or more).
  - **nDCG ideal:** computed from the corpus vocabulary, identical for all systems.
  - **Paired tests:** run on query words present in both systems. Coverage, and scores with missing words counted as 0, are reported next to them.
  - **Candidates:** each graph ranks its own words. For comparisons with Word2Vec and BioWordVec, all models rank the words of G3 at t = 10.
  - **G7, G8:** the most frequent co-occurring pairs among the words of G3, up to the edge count of G3.
  - **Seeds:** Word2Vec and Node2Vec training uses several threads, so a seed fixes initialization and walks but not the exact result; the 10 runs measure this variation too.
- 29 December 2026, 16:30: chance-level P@10 added to the MeSH table. Partial bladder cancer output had been seen while testing the evaluation script; no comparison, setting or test was changed.
