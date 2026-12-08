# Methods log

One entry per method / model structure, added when it is introduced. Results are dev Recall (2,000 held-out
train_gold queries, seed 42) unless marked Kaggle. Common fine-tuning recipe: 1 epoch, batch 32, lr 2e-5,
list-wise softmax loss with in-batch negatives (scale 20), warmup 10%.

## 1. BM25 (sparse)
- **Structure:** bag-of-words lexical scoring (bm25s, k1 1.5, b 0.75, English stopwords).
  Query = 5 reviews concatenated; document = title + store + features + description.
- **Why:** course baseline; exact word overlap (model names, brands).
- **Result:** R@10 0.3325, R@100 0.6935. Kaggle 0.36367. Misses are vocabulary mismatch, near-duplicate products, thin metadata.
- **Code:** `src/bm25.py`

## 2. Dense bi-encoder, concat query
- **Structure:** one encoder for queries and items, cosine similarity. Query = 5 reviews joined into one text,
  cut at 512 tokens (32.3% of queries are cut; 26.8% of review tokens lost). Items also cut at 512 (10.7%).
- **Why:** semantic matching for the vocabulary mismatch BM25 misses.
- **Result (zero-shot -> fine-tuned, R@10 / R@100):**
  minilm 0.2695/0.5960 -> 0.4380/0.8190; bert 0.0195/0.0910 -> 0.4680/0.8540;
  contriever 0.3910/0.7465 -> 0.5860/0.9075; **e5-base-v2 0.5080/0.8405 -> 0.6300/0.9255**
- **Kaggle:** e5 fine-tuned 0.64407 (dev 0.6300 -> dev is a reliable proxy)
- **Truncation check (e5 fine-tuned, dev R@10 by query length in tokens, `src/truncation_check.py`):**
  0-256 0.620 (539 q), 257-512 0.640 (833), 513-768 0.655 (310, cut), 769-1024 0.587 (150, cut),
  >1024 0.613 (168, cut). Recall rises with length up to 768, then drops once a third or more is cut.
  Small bins (std. error ~0.04), so the drop is not conclusive; even if the >768 bins reached 0.655 the overall
  gain would be < 1 point. Truncation fixes deprioritized in favour of reranking.
- **Code:** `src/dense.py --model e5 --train`

## 3. Dense bi-encoder, split reviews + mean
- **Structure:** each review encoded alone (max 256 tokens), query vector = normalized mean of the 5 review vectors
  (same ranking as averaging the 5 per-review cosine scores). No truncation of the query as a whole.
- **Why:** avoid losing the later reviews to the 512-token cut.
- **Result (e5):** zero-shot 0.4355/0.7935 -> fine-tuned 0.5365/0.8945, below concat (0.6300/0.9255).
- **Open hypotheses:** concat lets reviews interact at token level; the mean gives a short uninformative review the
  same 1/5 weight as a detailed one; the cut may cost less than expected.
- **Note:** training needs gradient checkpointing (160 reviews + 32 items per step run out of 24GB).
- **Code:** `src/dense.py --model e5 --train --split-reviews`

## 4. Dense bi-encoder, split reviews + self-attention aggregator
- **Structure:** one Transformer encoder layer (8 heads, pre-norm, no position embeddings -> order-invariant) over the
  5 review vectors, then mean. Output projections zero-initialized so it starts equal to method 3; inputs scaled by
  sqrt(dim). Trained jointly with the encoder (aggregator lr 1e-4). Related: Deep Sets (Zaheer et al. 2017),
  Set Transformer (Lee et al. 2019).
- **Why:** let reviews of the same product inform each other (vector-level interaction).
- **Result (e5, fine-tuned):** 0.5510/0.9010. Above split + mean (0.5365/0.8945) but still well below concat
  (0.6300/0.9255): vector-level interaction recovers only a small part of the gap.
- **Code:** `src/dense.py --model e5 --train --split-reviews --aggregator attention`

## 5. First-stage combination of sparse and dense (serial vs parallel)
- **Structure:**
  - serial: BM25 keeps its top-N (100 / 1000), the dense model re-orders only those.
  - parallel: both score the whole catalog, then fused by reciprocal rank fusion (RRF, k 60) or by a weighted sum
    of per-query z-normalized scores (BM25 weight alpha 0..1).
- **Why:** BM25 and dense fail on different queries; serial caps recall at BM25's, parallel does not.
- **Result (dev, R@10 / R@100):** dense alone 0.6305/0.9250; BM25 alone 0.3330/0.6935.
  serial BM25 top-100 -> dense 0.5435/0.6935, top-1000 -> dense 0.6195/0.8865 (capped by BM25's recall).
  parallel RRF 0.5505/0.9040 (equal weight lets the much weaker BM25 pull good items down).
  **parallel z-score alpha 0.1: 0.6415/0.9330** (best; 0.2 0.6380/0.9300, then falls steadily to BM25 at 1.0).
  Union of both top-100: 0.9420 (BM25-only hits 1.7%, dense-only 24.9%).
  -> BM25 helps only as a small correction to the dense score; serial use hurts. alpha picked on dev (optimistic).
- **Kaggle:** fused alpha 0.1 0.65605 (dense alone 0.64407).
- **Train-item exclusion test (`src/exclude_train_items.py`):** dropping the 20k train_gold items from the fused
  test ranking gives Kaggle 0.35784 (from 0.65605): about 45% of the correct test hits are train items, so the
  "test items are disjoint from train items" hypothesis is rejected. Train items make up 40% of the catalog, so
  test items look sampled from the whole catalog. Dev cannot show this: each item appears once in train_gold, so
  a dev gold item is never one of the other train items.
- **Code:** `src/candidates.py` (saves BM25 / dense / fused alpha 0.1 top-1000 for train/dev/test for reranking)

## 9. Train queries as a kNN memory (train reviews as item-side evidence)
- **Structure:** memory = train queries (5 reviews + gold item). knn = per-query z-score of the similarity between the
  query and every memory entry (dense: e5 fine-tuned concat vectors; both: 0.1 BM25 over train query texts + 0.9
  dense). The nearest entries vote for their items. (Item vector + beta * its train review vectors is the same score
  up to normalization: q.(item + beta*train_query) = q.item + beta*(q.train_query).) Uses only train_gold, like any
  kNN classifier; no test labels.
- **Why:** about 45% of correct test hits are train items (see 5), and reviews of the same product share wording
  that product metadata lacks.
- **Dev simulation:** dev gold items never have train reviews, so half of dev ("seen", 1,000) keeps 3 reviews as the
  query and puts the other 2 into the memory under its gold item; the other half ("unseen") keeps 5 reviews and has
  no entry. Memory 19,000 entries. Overall = 0.4 seen + 0.6 unseen (test share of train items). The 3/2 split is
  harder than test (5/5), so the simulation gives direction, not size.
- **Neighbour quality (dense):** the gold item's entry is the 1st neighbour for 19.6% of seen queries, in the top-10
  for 49.9% (BM25 alone 4.7% / 17.1%). But the 1st neighbour's z is ~6 for every query (seen 6.11, unseen 5.96;
  the max of 19k z-scores) and the 1st-2nd gap barely differs (0.34 vs 0.26): this similarity cannot tell whether
  the query's item is in the memory at all.
- **Result 1, score bonus** first stage + gamma * max(0, knn - tau) on the memory items (dev R@10, first stage: seen
  0.5620, unseen 0.6430, overall 0.6106): seen up to 0.6770 (+11.5) but unseen falls to 0.392 even at the mildest
  setting (gamma 0.25, tau 1); best overall 0.5808 (gamma 0.25, tau 3). Every query gets bonuses for many train items
  and the top-10 score gaps are small, so wrong train items flood the top-10. Rejected.
- **Result 2, insertion** top-10 = first-stage top (10 - m) + the m nearest entries' items, only when the 1st-2nd gap
  > margin (Recall@10 ignores order, so at most m slots are given up): best dense, m 2, margin 0.5: seen 0.5810
  (+1.9), unseen 0.6410 (-0.2), overall 0.6170 (+0.6). Losses bounded as intended, gains small: only the 1st-3rd
  neighbours are used, and when the 1st neighbour is right the first stage often already has the item.
- **Kaggle, insertion (first stage only):** 0.66713 vs 0.65605 for the first stage (+1.1), about twice the dev
  simulation's +0.6, as expected: on test the query and the memory both have all 5 reviews.
- **Result 3, candidate pool for the reranker** (R@100 = the reranker's ceiling; first stage seen 0.8850, unseen
  0.9380, overall 0.9168):

  | Pool (dense neighbours) | seen | unseen | overall |
  |---|---|---|---|
  | replace top-5 (first-stage top-95 + 5) | 0.9020 | 0.9370 | 0.9230 (+0.62) |
  | replace top-10 | 0.9090 | 0.9350 | 0.9246 (+0.78) |
  | replace top-20 (first-stage top-80 + 20) | 0.9160 | 0.9310 | 0.9250 (+0.82) |
  | add top-20 (up to 120 candidates) | 0.9240 | 0.9380 | 0.9324 |

  "both" similarity is 0.1-0.2 lower everywhere. "Replace" keeps the reranking cost and is the fair comparison;
  "add" has no fair baseline (first-stage top-120 not measured), and its unseen cannot drop by construction. Seen
  gains +3.1 in the pool vs +1.9 by insertion: the reranker, not a fixed slot, decides on the neighbours. With the
  current reranker turning R@100 into R@10 at about 0.75 (0.6955 / 0.933) the expected gain is at most ~+0.6; the
  reranker is not checked on the simulation (it would need the 3-review queries), only on Kaggle.
- **Bottleneck:** query-to-query similarity quality (e5 fine-tuned only for query-to-item), not the combination rule.
  Next: better query-to-query similarity (review-level 5x5 matching, or an encoder trained on train reviews split
  2/3 of the same item).
- **Code:** `src/knn.py` (writes `outputs/knn_top10.csv` and the pool `outputs/candidates/test_knn.npz`), then `src/rerank.py --test --test-candidates test_knn`

## 6. Late-interaction reranker (ColBERT-style MaxSim) — planned
- **Structure:** token-level vectors (projected to 128 dims); score = sum over review tokens of the max similarity to
  any item token. Reviews and item encoded separately, so no 512-token cut on the query.
  Reranks first-stage top-100. Init from e5 fine-tuned vs colbert-ir/colbertv2.0 (card: trained on MS MARCO
  passage ranking; paper: distilled from ms-marco-MiniLM-L6 cross-encoder; no Amazon data mentioned).
- **Why:** 29.6% of gold items sit at ranks 11-100 of e5; a cross-encoder would need reviews + item in 512 tokens.
- **Result:** not started.

## 7. Cross-encoder reranker
- **Structure:** (query, item) pair read jointly by one Transformer -> relevance logit; reranks first-stage top-100.
  Two query forms: concat (5 reviews joined; the pair is cut to 512 tokens, longer side first) and per-review
  (each review paired with the item, 5 logits combined by mean / max / logsumexp; nothing cut from the query side).
  Models: cross-encoder/ms-marco-MiniLM-L6-v2 / L12-v2 (MS MARCO only, no Amazon data on the cards).
- **Why:** full token-level attention between reviews and item text; the standard reranker from the course.
- **Fine-tuning (learning-to-rank):** each of the 18k train queries gets its gold item + 15 hard negatives sampled
  from its fused top-100; 1 epoch, 16 queries (256 pairs) per step, lr 2e-5. Per-review training pairs every review
  with the same 16 items. Losses: pointwise (BinaryCrossEntropy), pairwise (RankNet), listwise (LambdaLoss).
- **Final score:** (1-w) * z(first-stage score) + w * z(cross-encoder score) over the top-100, w picked on dev.
- **Result (minilm6, reranking fused top-100, dev R@10; first stage 0.6415, ceiling R@100 0.9330):**
  - zero-shot, alone: concat 0.2860; per-review mean 0.4390, logsumexp 0.4015, max 0.3785. All below the first
    stage and below zero-shot e5 (0.5080). Hypothesis: MS MARCO pairs a short question with an answering passage,
    not reviews with product metadata.
  - fine-tuned BCE, concat: alone 0.5505; mixed best 0.6635 (w 0.3).
  - **fine-tuned BCE, per-review:** alone mean 0.5985 / max 0.5775 / logsumexp 0.6025; mixed best mean 0.6890
    (w 0.4), max 0.6885 (w 0.4), **logsumexp 0.6955 (w 0.5)**. Per-review beats concat by ~3 points mixed, ~5 alone
    (no 512-token cut). The three combiners are within dev noise (std. error ~0.01).
  - fine-tuned RankNet (pairwise: gold vs each of the 15 negatives, same review), per-review: alone mean 0.6025 /
    max 0.5840 / logsumexp 0.6130 (all above BCE), mixed best mean 0.6860 (w 0.5), max 0.6770 (w 0.4), logsumexp
    0.6865 (w 0.5) (below BCE's 0.6955). Ranking-only loss reranks better alone; BCE's scores mix better with the
    first stage. Differences are within dev noise.
  - fine-tuned LambdaLoss (listwise: the same gold-vs-negative pairs as RankNet, each weighted by how much fixing it
    would raise NDCG under the current ranking, NDCGLoss2++ scheme, library defaults), per-review: alone mean 0.6205
    / max 0.5800 / logsumexp 0.6135 (best alone of the three losses), mixed best mean 0.6915 (w 0.5), max 0.6755
    (w 0.5), logsumexp 0.6875 (w 0.5). Order mixed: BCE 0.6955 > LambdaLoss 0.6915 > RankNet 0.6865, all within
    dev noise. With one gold in a 16-item list the NDCG weight mostly tracks the gold's current rank, so little
    room over RankNet.
  - ensemble BCE + RankNet (equal-weight mean of z-scored scores, `--ensemble`): alone logsumexp 0.6245 (+1.2 over
    the better single), mixed best 0.6930 (w 0.5), below BCE alone mixed (0.6955). The two cross-encoders differ a
    little, but mixing with the first stage already supplies that complementary signal: same model, different
    loss is not diverse enough to justify 2x test inference.
  - ensemble BCE + LambdaLoss: mixed best 0.6930, again below BCE alone (0.6955): same conclusion, two losses on
    the same model add no diversity.
  - Fine-tuning lifts the cross-encoder alone by ~16-26 points, but it only beats the first stage when mixed with it:
    the two make different errors.
- **Rerank depth (why 100):** first-stage R@k on dev: 100 0.9330, 150 0.9545, 200 0.9675, 300 0.9830, 500 0.9930,
  1000 0.9955. Where the reranker's hits come from (per-review BCE, logsumexp, w 0.5), by the gold's first-stage
  rank:

  | Gold's first-stage rank | Queries | Reranked into top-10 |
  |---|---|---|
  | 1-10 | 1,283 | 94.9% (65 pushed out) |
  | 11-20 | 216 | 45.4% |
  | 21-50 | 233 | 24.5% |
  | 51-100 | 134 | 13.4% |
  | 101-200 (not reranked) | 69 | — |

  The rows reproduce the dev score (1,218 + 98 + 57 + 18 = 1,391 / 2,000 = 0.6955). The share falls with depth, so
  ranks 101-200 would add about 69 x 5-8% = ~5 queries (+0.2 points, extrapolated, not measured) for 2x inference
  time, plus 100 more negatives that can push out top-10 golds. Depth stays 100. The larger loss is inside the pool:
  294 golds at ranks 11-50 (15% of dev) not lifted into the top-10, and 65 top-10 golds pushed out: reranker quality,
  not depth, is the lever (next: MiniLM-L12, more negatives).
- **After stage 2 (where the gold ends up, per-review LambdaLoss, mean, w 0.5, dev R@10 0.6915):**

  | Gold's stage-2 rank | Queries |
  |---|---|
  | 1-10 | 1,383 (69.2%) |
  | 11-20 | 207 (10.3%) |
  | 21-30 | 89 (4.5%) |
  | 31-50 | 106 (5.3%) |
  | 51-100 | 81 (4.0%) |
  | not in top-100 | 134 (6.7%) |

  296 golds (14.8%) sit just below the cut at ranks 11-30: the room for a third stage that reorders only the
  top-30 (30% of the stage-2 pairs, so a ~3x larger model at the same cost). How much of it a stronger model
  recovers, and how many top-10 golds it pushes out, is not measured.
- **Hub penalty (rejected on dev):** train_gold has one query per item (20,000 queries, 20,000 distinct items), so
  an item in many queries' top-10 is suspect. Wrong top-10 items do appear in more dev queries' top-10 than gold
  items (mean 1.73 vs 1.43), but mixed - beta * log(count) gives R@10 0.6905-0.6915 for beta 0.1-0.5 and 0.6860 at
  0.8 (0.6915 without): no gain. Dev has 2,000 queries, so counts are mostly 1-2; test (19,858) would give ~10x
  counts, but it cannot be checked offline and whether test also has one query per item is unknown. It would also
  be transductive (uses all test queries together, no labels).
- **Review language (checked, ignored):** a language detector on the test reviews gives 98.9% English, 0.5% Spanish,
  0.5% unsure, the rest scattered (27 too short to call). A stopword heuristic agrees and shows the same mix in
  train_gold: ~0.5% Spanish reviews, 2.3% of queries with at least one, while only 22 of 50,000 catalog items look
  Spanish. Queries cannot be dropped (every test query needs a prediction) and each affected query still has ~4
  English reviews, so dropping or down-weighting these reviews is worth at most ~0.2 points (estimate, not
  measured), inside the dev noise. Translating is ruled out (review text must not go to an external LLM). No
  preprocessing.
- **Rank shift, stage 1 -> stage 2 (`src/rank_shift.py`, Colab dev scores of per-review LambdaLoss, mean, w 0.5):**
  kept in the top-10 61.1%, lifted from 11-100 into the top-10 7.8%, dropped out of the top-10 3.1%, stuck at 11-100
  21.2%, outside the fused top-100 6.7%. The stuck golds (4x the lifted ones, 3x the out-of-pool ones) are the main
  loss. Golds starting at stage-1 ranks 51-100 (134): 36 reached the stage-2 top-30, 98 did not. Of 19 features
  (Mann-Whitney, AUC = P(riser's value > stayer's)) only one passes p < 0.01: the gap between the gold's best single
  review score and its 5-review mean (median 2.29 vs 1.58, AUC 0.68, p 0.002). Weaker hints: the longest review is
  longer for risers (146 vs 94 words, p 0.02) and the item's feature text shorter (77 vs 126 words, p 0.03).
  Ratings, helpful votes, verified share, review date span and the stage-1 gap show nothing. Reading: a deep gold
  rises when one review names something specific; the stuck ones have 5 uniformly generic reviews, where a bigger
  reranker has little to read and evidence must come from outside the text (see 11). From 31-100 into the top-10
  only 26 golds rose, too few to separate.
- **Cost:** per-review test reranking is 19,858 x 100 x 5 = 9.9M pairs, ~6.5 h on the L4 in fp32 (~400 pairs/s);
  inference now runs under fp16 autocast.
- **Kaggle:** per-review BCE, logsumexp, w 0.5: **0.71608** (fused first stage 0.65605; dev gain +5.4 -> Kaggle
  +6.0, so the dev-picked w did not overfit). Per-review LambdaLoss, mean, w 0.5: **0.72011** (best so far, +0.4
  over BCE). Dev ranked them the other way (0.6915 < 0.6955); both gaps are inside the noise (~±1 point on dev
  2,000 queries, similar on Kaggle), so the two losses are tied, not ordered. Larger models (MiniLM-L12, 2 epochs,
  electra-base, e5_ft init) pending. Reproduction: the LambdaLoss run retrained on a Colab L4 gives dev 0.6890 and
  Kaggle 0.71840 (SageMaker run 0.6915 / 0.72011): GPU-level numeric differences, so report 0.718-0.720.
- **Code:** `src/rerank.py --train --loss {bce,ranknet,lambda} --query-form {concat,per-review} [--test]`

## 8. Learned fusion: logistic regression / LightGBM LambdaRank over stage scores (`src/learned_fusion.py`)
- **Why:** the final score of 11 is hand-set (z(stage 2) + thresholded date and text bonuses, gamma / tau from a
  grid). It can only add bonuses, never penalize, and cannot make the date count more when stage 2 is unsure.
- **Structure:** one row per (query, fused top-100 candidate), label = gold. 12 features: fused z / rank, BM25 z,
  dense z, stage-2 per-review mean z / max z / rank, date (v2) / 1-over-its-rank among memory candidates / has train
  reviews, r2r mean / max (stage-2 top-50 only, as scored on test). Per-review features (std, min, 1-2 star x0.5
  weighted mean, 1-2 star share) with `--per-review`, from `review_weights.py`'s saved per-review scores.
  Models: logistic regression (standardized, missing = worst value) and LightGBM LambdaRank (300 trees, 15 leaves).
- **Training data:** the dev simulation of 11 only, 5-fold by query. Train queries cannot be used: stage 1, stage 2
  and r2r were trained on them, so their scores there are in-sample. Test: fit on all 2000 dev queries.
- **Result (dev simulation, R@10 overall / seen / unseen, 5-fold out-of-fold):**

  | Final score | Overall | Seen | Unseen |
  |---|---|---|---|
  | Stage 2 alone | 0.6906 | 0.6810 | 0.6970 |
  | Hand-set bonuses (11, tuned on all of dev, optimistic) | 0.7278 | 0.7950 | 0.6830 |
  | **Logistic regression** | **0.7550** | 0.8150 | **0.7150** |
  | LightGBM LambdaRank | 0.7448 | 0.8090 | 0.7020 |

  The gain is mostly on unseen queries (+3.2 over the hand-set score): logistic weights are has-train-reviews -1.80,
  date +1.00, i.e. a train item whose reviews are far in time from the query is pushed DOWN, which frees top-10 slots
  for golds without train reviews. The hand-set bonus could only push train items up (unseen lost 1.4 points).
  Stage 1 still carries weight next to stage 2 (fused z +0.58, ce mean z +0.57). LightGBM is worse with 2000
  queries; its gain goes half to the stage-2 rank. ~19% of test top-10 items change vs the 0.76835 submission.
- **Caveats:** the dev simulation has 2 train reviews per item and 3-review seen queries; test has 5 and 5, so the
  date and r2r features are sharper on test than the weights were fit for. Seen share 0.4 is an estimate.
- **Kaggle:** logistic **0.79595** (+2.76 over the hand-set 0.76835; dev simulation +2.7). Best so far; run.sh.
- **Code:** `python3 src/learned_fusion.py [--per-review] [--test]` (CPU, ~1 min; writes
  `outputs/fusion_{logistic,lgbm}[+reviews].csv`).

## 10. Category tree (train queries carry a 4-level category path; items and test queries do not)
- **Error analysis first (stage 2: per-review LambdaLoss, mean, w 0.5, Colab dev R@10 0.6890, 622 misses):** dev
  recall by the query's category, and the category of the top wrong item in each miss (known only when that item
  is a train_gold item: 330 of 622 misses). z = (category R@10 - overall) / standard error.

  | Level-1 category | Queries | Stage-1 R@10 | Stage-2 R@10 | R@100 | Misses | z | Top wrong item same leaf / same level-1 |
  |---|---|---|---|---|---|---|---|
  | Kitchen & Dining | 1,171 | 0.670 | 0.710 | 0.945 | 340 | +1.5 | 74% / 96% |
  | Home Décor Products | 304 | 0.684 | 0.711 | 0.924 | 88 | +0.8 | 67% / 93% |
  | **Furniture** | 194 | 0.495 | **0.577** | **0.871** | 82 | **-3.4** | 78% / 96% |
  | Bath | 130 | 0.631 | 0.654 | 0.946 | 45 | -0.9 | 77% / 92% |
  | Storage & Organization | 57 | 0.421 | 0.579 | 0.895 | 24 | -1.8 | 80% / 100% |
  | Vacuums & Floor Care | 56 | 0.643 | 0.714 | 0.946 | 16 | +0.4 | 73% / 100% |
  | Bedding | 34 | 0.618 | 0.647 | 0.912 | 12 | -0.5 | 40% / 100% |
  | Heating, Cooling & Air Quality | 31 | 0.516 | 0.710 | 1.000 | 9 | +0.2 | 100% / 100% |
  | 5 smaller categories | 23 | 0.696 | 0.739 | 0.870 | 6 | +0.5 | 67% / 67% |

  Level 2 (17 nodes with >= 30 queries): only Home Décor Accents differs beyond 2 standard errors (0.788, z +2.2);
  Kitchen Storage & Organization (0.628, -1.9), Bedroom Furniture (0.583, -1.8) and Clothing & Closet Storage
  (0.582, -1.7) are close.
- **Findings:**
  1. Misses are spread roughly in proportion to category size; Furniture is the only clearly weak level-1
     category, and 30% of its misses (25 of 82) are golds outside the top-100, so part of it is a first-stage
     limit no reranker can fix.
  2. The reranker gains most where the first stage is weakest (Storage +0.158, Heating +0.194, Clothing & Closet
     Storage +0.145, Small Appliances +0.118) and nothing on Home Décor Accents or Cookware.
  3. **The confusions are within a category:** in 74% of the known misses the item that beats gold is in the same
     leaf, in 95% the same level-1 category. A category match score cannot separate items of the same leaf, so
     it can fix at most the ~5% of misses with a different level-1 category (~30 queries, ~1.5 points, an upper
     bound that assumes all ten items above gold are pushed down). The lever is fine-grained discrimination inside
     a category (variants, sizes, models): a stronger third-stage reranker, not category features.
- **Structure (`src/category.py`):** leaf classifiers (TF-IDF 1-2 grams + logistic regression by SGD, 500 leaves).
  Query side: trained on train queries' reviews. Item side: trained on train_gold items' text, those items scored
  5-fold out-of-fold. Tree match at level l = sum over level-l nodes of P_query(node) * P_item(node); added to the
  stage-2 mix as + gamma * z(match), over the stage-2 top-100.
- **Classifier accuracy on dev (top-1):** query leaf 0.667 (top-10 0.947), level-1 0.852; item leaf 0.804, level-1
  0.929.
- **Result (rejected):** dev R@10 0.6890 without; best 0.6905 (level 3, gamma 0.1, +3 queries = noise); every
  level falls from gamma 0.2 on (0.5: 0.659-0.668; 1.5: 0.519-0.532). As the error analysis predicted, the category
  carries no information the rerankers lack: the confusions are inside a leaf, and a query classifier that misses
  the leaf one time in three pushes golds down more often than it rescues them. No test run. A heavier category
  model (graph / GNN over the tree) is dropped for the same reason: its ceiling is the ~5% cross-category misses.
- **Code:** analysis script kept outside the repo (scratchpad `category_errors.py`);
  `python3 src/category.py --scores minilm6_per-review_lambda`

## 11. Train reviews as item evidence: review-to-review cross-encoder and review dates
- **Why:** about 45% of correct test hits are train_gold items (5), each with 5 other reviews of the same product in
  train_gold. No test review is a copy of a train review (0 exact matches of 15+ words), so the evidence has to be
  similarity. kNN with e5 query-to-query similarity (9) was weak because e5 was trained query-to-item.
- **Text structure (`src/review_match.py`):** a cross-encoder (start: ms-marco MiniLM-L6) trained on review pairs:
  every review of each of the 18k train-split items is an anchor; positive = another review of the same item;
  negatives = one review each of 3 other train items from the query's fused top-100 (the items it must separate at
  test time; random train items if too few). LambdaLoss over lists of 4, 1 epoch. Feature for a (query, candidate
  with train reviews) = mean / max / mean-over-query-reviews-of-max of the review-pair logits.
- **Date structure:** reviews of one product cluster in time (median span of a train query's 5 reviews 612 days vs
  2,502 for 5 random reviews), so date = -log(1 + days between the median dates of the query's and the candidate's
  reviews) (v1; v2 below uses the nearest review). Text-free, so it also works when every review is generic. Rating gap was tested and carries nothing.
- **Combination:** stage-2 mixed score (z) + gamma_date * max(0, date - tau_date) + gamma * max(0, text - tau), only for
  candidates that have train reviews; the thresholds keep weak matches from pulling train items over golds without
  memory. Picked on dev in that order (date first, then the text bonus on top), not jointly, to limit dev overfitting.
- **Dev simulation (as 9):** half of dev ("seen") keeps 3 reviews as the query and its gold item gets the other 2 as
  memory; the other half ("unseen") keeps 5 and its gold has none; train items' memory is cut to 2 random reviews so
  the gold is not outnumbered. Overall = 0.4 seen + 0.6 unseen. Pessimistic for test, where both sides have 5 reviews
  (25 pairs instead of 6, and a steadier median date). Caveat: train items' memory reviews were seen in training,
  the simulated golds' were not; on test both were.
- **Result (dev simulation, R@10 overall / seen / unseen; stage 2 alone 0.6906 / 0.6810 / 0.6970; 45.6% of the
  top-100 candidates have train reviews, ~43 per query):**

  | Bonus | Gold ranked first among memory candidates (random 2.6%) | Overall | Seen | Unseen |
  |---|---|---|---|---|
  | Text, mean of max, top-50, gamma 0.5 | 26.1% (mean 26.5%, max 22.8%) | 0.7022 (+1.2) | 0.7310 | 0.6830 |
  | **Date, gamma 0.5, all top-100** | 19.2% (generic-review third 18.7%, specific third 23.5%) | **0.7220 (+3.1)** | 0.7850 | 0.6800 |

  Date beats text although it ranks the gold first less often: its signal does not fade on generic reviews, which
  are exactly the stuck queries (7, rank shift). Unseen golds lose 1.4-1.7 points (memory items pushed over them);
  the seen gain outweighs it at a 0.4 share. Text and date are different evidence; the combination is pending.
  Gold median date gap 149 days vs 832 for the other memory candidates. Text: gold mean logit -5.74 vs -6.42, a small
  margin; the text bonus was picked from 180 settings, so +1.2 is optimistic.
- **Kaggle:** date bonus alone on the Colab stage-2 run: **0.76301** (stage 2 alone 0.71840, +4.5; best so far). The
  test gain is larger than the dev simulation's +3.1, as expected from 5-vs-5 reviews and the larger seen share of
  real test hits (~45%). Text bonus alone (mean of max, top-50, gamma 0.5): **0.73950** (+2.1; dev simulation +1.2).
  Date is worth twice the text bonus on test as on dev. Text + date (no retraining: the date feature is not learned,
  only combined; dev picks date gamma 0.5, then text mean of max, top-50, gamma 0.25: dev simulation 0.7240, +0.2 over
  date alone): **0.76472** (+0.17 over date alone, 11% of test top-10s changed). The two bonuses rescue mostly the
  same golds; date carries most of the train-item evidence.
- **Date feature, v2 (nearest review):** same-item gaps are short but an item's own reviews span ~2 years, so a median
  blurs them. Dev simulation, gold vs other memory candidates (928 seen queries with gold in the top-100): same item
  median gap 148 days (74% within a year) vs 832 for top-100 candidates and 961 for random train items (26% / 22%);
  so date is nearly independent of text similarity. Gold's rank among memory candidates by date alone, four forms:

  | Date feature (days, smaller = closer) | Gold 1st | Top-3 | Top-10 | MRR |
  |---|---|---|---|---|
  | Median-to-median gap (v1) | 19.2% | 39.5% | 75.5% | 0.353 |
  | Closest single review pair | 15.7% | 37.3% | 73.0% | 0.329 |
  | **Mean over query reviews of the gap to the nearest memory review (v2)** | **21.4%** | **45.2%** | **78.9%** | **0.390** |
  | Gap between the two date ranges (0 if they overlap) | 18.8% | 38.1% | 74.9% | 0.346 |

  With v2 (same gamma 0.5 picked): date alone 0.7250 (v1 0.7220); text + date 0.7278 (v1 0.7240; text max, top-50,
  gamma 0.25). Kaggle text + date v2: **0.76835** (+0.36 over v1, about the dev gain; ~10% of top-10 items changed).
  Figure `outputs/analysis/date_gap.png` (cumulative share of gaps; gold's date rank among candidates).
- **Code:** `python3 src/review_match.py --train --loss lambda [--test]` (writes `checkpoints/r2r_<name>`,
  `outputs/bonus_<parts>.csv`); `python3 src/review_match.py --model none --test` for the date bonus alone.
