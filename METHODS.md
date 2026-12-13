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
- **Review metadata as review weights (checked, no effect):** verified_purchase and helpful_vote are used nowhere
  but rank_shift's analysis. Dev, single-review accuracy of the stage-2 per-review scores (gold top-1 among the 100):
  unverified reviews (11%) are MORE accurate than verified ones (22.9% vs 13.7%; 60+ words 24.5% vs 17.6%; they are
  longer, median 112 vs 47 words, likely Vine-style detailed reviews); 5+ helpful votes 17.1% vs 13.7% at 0, mostly
  length (60+ words: 19.3% vs 18.0%). As weights in the 5-review CE mean (CE-only R@10 over the top-100, 0.6155
  unweighted, 0.6250 with sqrt(words)): unverified x0.25-x3 gives 0.5990-0.6155, (1 + votes)^0.25-1 gives
  0.5925-0.6155 (0.6045-0.6230 with sqrt(words)): never above unweighted. The raw-logit mean already gives a
  specific review more pull (larger score spread); votes measure usefulness to shoppers, not item identity, and a
  1,000-vote review would drown the other four. Same distributions on train / dev / test (89% verified, ~70% of
  reviews with a vote). Not used.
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
- **Kaggle:** logistic **0.79595** (+2.76 over the hand-set 0.76835; dev simulation +2.7). Input of 12 (run.sh).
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

## 12. One query per item: soft assignment over all test queries (`src/assign.py`)
- **Why:** train_gold gives each of its 20,000 queries a different item. If test was built the same way, two test
  queries never share a gold item. The best submission (8, 0.79595) puts the same item at rank 1 for several queries
  in 3,526 cases, covering 8,608 of the 19,858 test queries (43%), so at least 5,082 of those rank-1 picks must be
  wrong. (Within a split only: about 45% of test golds are train items, see 5.)
- **Structure:** Sinkhorn-style balancing. P = softmax(fusion score / T) over each query's 100 candidates; then 50
  times: divide every candidate of an item by max(1, the item's total P over all queries), renormalize each query to
  sum 1. Rank by P. No labels, no training; transductive (uses all test queries together). CPU, seconds.
- **Dev cannot measure it:** 2,000 dev queries share a rank-1 item in only 91 queries (test 8,608), and R@10 is the
  same 0.7550 / 0.8150 / 0.7150 for every T (0.25-4). The earlier hub penalty (7) failed on dev for the same reason.
  T is therefore picked on Kaggle, from three values only.
- **Result (Kaggle, on the logistic fusion):**

  | T | queries sharing a rank-1 item | rank-1 changed | top-10 items replaced / query | Kaggle |
  |---|---|---|---|---|
  | none | 8,608 | - | - | 0.79595 |
  | 1.0 | 7,014 | 10.4% | 0.58 | 0.80199 |
  | **0.5** | 4,388 | 19.8% | 1.08 | **0.80481** |
  | 0.25 | 2,292 | 25.0% | 1.21 | 0.79970 |

  Rising with strength up to 0.5 confirms the one-query-per-item structure in test (a wrong assumption would lose
  points). 0.25 over-trusts the scores and pushes golds out. Applied after 13 in run.sh (0.81387).
- **Not done:** applying it in stage 1 (to change the 100-candidate pool): stage-1 scores are much weaker, the only
  extra gain is golds at ranks 101+ (6.6% of dev, rarely lifted), and every later stage would need re-scoring.
  Learning the assignment (a listwise layer over competing queries): no training data with test's density (dev has
  ~1% of queries in a collision; train-query scores are in-sample).
- **Code:** `python3 src/assign.py [--run fusion_logistic] [--temperature 0.5] [--test]` (writes
  `outputs/assign_<run>_T<T>.csv`).

## 13. Stage 3: bge-reranker-base on the fusion's top-50, as two more fusion features (`stage3_bge.sh`)
- **Withdrawn (2026-12-11):** the TA ruled that only checkpoints whose public documentation names their training
  data may be used; the bge-reranker-base card says only "multilingual pair data", so it is removed from run.sh
  and pool.sh. Submissions 17-23 and 26 used it and are not eligible as final.
- **Why:** after 8, 296 dev golds sat at ranks 11-30 of stage 2; a larger cross-encoder might separate them.
  bge-reranker-base (278M, XLM-RoBERTa; ~12x MiniLM-L6) is not trained on Amazon reviews.
- **Structure:** fine-tuned exactly like stage 2 (per-review query, LambdaLoss, 7 negatives from each train query's
  fused top-50), then it scores the learned fusion's (8) top-50 on dev and test. Its per-review mean and max are
  z-scored per query and added to the logistic fusion as features "stage 3 mean z" / "stage 3 max z" (14 features);
  candidates below the top-50 get the worst value. One NVIDIA L4 (SageMaker): training ~3.5 h, then dev and test scoring.
- **Result, alone (dev, unweighted R@10 on the fusion's top-50):** bge mean 0.6005 / max 0.6110 vs MiniLM mean 0.6215 /
  max 0.5960: the bigger model does not match reviews to items better. Mixed into the fusion order with the best weight:
  0.7660 vs 0.7650 (+0.001).
- **Result, as fusion features (dev simulation, 5-fold, R@10 overall / seen / unseen):**

  | Fusion | Overall | Seen | Unseen |
  |---|---|---|---|
  | Logistic, 12 features (8) | 0.7550 | 0.815 | 0.715 |
  | **+ bge, top-50** | **0.7594** | 0.814 | **0.723** |
  | + bge, top-30 | 0.7596 | 0.819 | 0.720 |
  | LightGBM + bge, top-30 | 0.7580 | 0.815 | 0.720 |

  "stage 3 max z" gets the third-largest weight (+0.95, after has-train-reviews -1.76 and date +1.00): useful as a
  second opinion, not as a replacement. Depth 30 = 50, so 50 (one setting less). The gain is on unseen queries.
- **Kaggle:** with the assignment of 12 (T = 0.5, not re-tuned): **0.81347** (+0.0087 over 0.80481; dev +0.0044).
  ~20.5% of test rank-1 items differ from the 0.80481 submission. T re-checked on this fusion:

  | T | queries sharing a rank-1 item (of 8,325) | rank-1 changed | Kaggle |
  |---|---|---|---|
  | 0.35 | 2,932 | 22.0% | 0.81216 |
  | 0.5 | 4,103 | 19.1% | 0.81347 |
  | **0.75** | 5,596 | 14.2% | **0.81387** |

  0.75 vs 0.5 (+0.0005) is within noise; kept since it is the best submission. Best so far; run.sh (T = 0.75).
- **Code:** `bash stage3_bge.sh` (GPU), then `python3 src/learned_fusion.py --stage3
  bge_per-review_lambda_top50-of-fusion_logistic --test` and `python3 src/assign.py --run
  "fusion_logistic+bge_per-review_lambda_top50-of-fusion_logistic" --test --temperature 0.75`.

## 14. LLM document expansion, GPT-4o mini (`src/expand_items.py`): real signal, but redundant after stage 2-3
- **What:** doc2query on the item side. GPT-4o mini reads catalog text only (title, features / description first 300
  chars; TA-approved, no review text) and writes phrases a reviewer might use. 100 items per call, temperature 0,
  every prompt / output logged in `outputs/llm_log/<variant>/`; the first failure stops the run, no silent retries.
- **Prompts (pilot, same 296 items):** v1 free list: 25% of the words new to the item text, 31% praise ("durable",
  "versatile"). v2 "words not in the text, no praise": 37% new, still 35% praise (forbidding did not work; in 7,844 v2
  items "design" 87%, "stylish" 72%, "perfect" 69%). **v3 four slots** (names / uses / used with / problems, nouns or
  verbs only): 54% new, 3% praise, e.g. a rolling pin -> "dough; flour", a drying mat -> "slipping; odor retention".
  Slots leave no place for praise, which a ban could not do.
- **Run:** v3 over the catalog, 553 calls (~10% of items per call are skipped by the model; two fill passes), 49,862 /
  50,000 items, 0 failed calls, tokens 7.2M in / 2.5M out. Calls used in total: 647 of 1,000 (3 failed before
  credits, v1 pilot 3, v2 88 stopped, v3 553).
- **Result 1, the phrases carry signal (dev, BM25 over the full catalog):**

  | BM25 index | R@10 | R@100 | R@1000 |
  |---|---|---|---|
  | item text (stage 1) | 0.3330 | 0.6940 | 0.9200 |
  | phrases alone | 0.1660 | 0.5280 | 0.8970 |
  | **item text + phrases** | **0.3625** | **0.7275** | **0.9410** |

  Against the current fusion's 20 best wrong items, the gold's BM25 wins 63.7% (item text) vs 66.4% (+ phrases).
- **Result 2, but not as fusion features (dev, 5-fold):** logistic 0.7586 vs 0.7594 without; weights +0.02 (phrases)
  and -0.06 (item + phrases). The cross-encoders of stage 2-3 already bridge "dough" <-> "rolling pin" for the
  candidates, so the phrases add nothing they do not see. Not submitted (weights ~0, predictions ~ the 0.81387 file).
- **Result 3, stage 1 (approximation, no GPU):** z(dense) recovered exactly from the saved fused top-1000 (error 1e-15),
  BM25 swapped for item + phrases: fused R@100 0.9330 -> 0.9355 (alpha 0.1) / 0.9365 (alpha 0.2), i.e. 5-7 more golds
  of 2,000 in the candidate pool. Using it needs stage 2, r2r and stage 3 re-scored (GPU, many hours) for at most a
  few of those reaching the top-10. Not done.
- **Plumbing check:** item titles as stand-in phrases gave 0.7584 (noise level), so a useless feature does no harm.
- **Code:** `python3 src/expand_items.py --variant v3 [--limit N]` (resumable), then
  `python3 src/learned_fusion.py --stage3 ... --expansion expansions/v3.json`.

## 15. Lexical variants as fusion features, no LLM (`src/bm25_variants.py`, `--extra NAME`)
- **Why:** stage 1 BM25 has no stemming ("heating" never matches "heat"); and reviews often name an item by words the
  catalog text does not use. Both are cheap to test as fusion features before spending LLM calls.
- **Structure:** own sparse BM25 (k1 1.5, b 0.75, Lucene idf, sklearn English stopwords) over item text, scoring only
  each query's fused top-100. bm25_stem: Snowball stems on both sides. bm25_rm3: pseudo-relevance feedback, P(t|R) =
  mean tf/length over the stage-2 top-10 items, its 20 strongest terms not in the query as a weighted second query
  (the plain-query part is already "bm25 z"). CPU, under a minute for dev + test.
- **Alone (dev, rerank the 100 candidates by this score only, R@10):** stage-1 BM25 0.4040, bm25_stem 0.4475,
  bm25_rm3 0.3150 (per-query correlation with stage-1 BM25: 0.68 and 0.23).
- **Result (dev simulation, 5-fold, R@10 overall / seen / unseen; base = 13, 14 features):**

  | Fusion | Logistic | LightGBM |
  |---|---|---|
  | 13 (bge) | 0.7594 / 0.814 / 0.723 | 0.7546 |
  | **+ bm25_stem** | **0.7644 / 0.819 / 0.728** | 0.7672 |
  | + bm25_rm3 | 0.7582 / 0.811 / 0.723 | 0.7584 |
  | + both | 0.7634 / 0.821 / 0.725 | 0.7626 |

  Stemming helps both seen and unseen (+0.5 each); weight +0.24, and the unstemmed "bm25 z" drops to ~0: it replaces
  it. RM3 adds nothing, likely because the stage-2 top-10 are the items the reranker already likes, so their words repeat what it saw (not tested further).
  Logistic kept (the assignment temperature was tuned on its scores; LightGBM's are on another scale).
- **Kaggle:** with the assignment (T = 0.75): 0.81347 (confirmed by a second upload), vs 0.81387 without stemming:
  no gain. By chance exactly the bge-only T = 0.5 score, though the files differ (top-10 sets differ for 13,743
  queries; most changes swap non-gold items). Not adopted; run.sh unchanged.
- **Lesson, dev resolution:** paired on dev, stemming turns 24 misses into hits and 14 hits into misses (net +10 of 2,000,
  sign test p = 0.14). bge (13) was net +7 (53 / 46, p = 0.55) and still gained +0.0087 on Kaggle. So the 2,000-query
  dev cannot separate changes of ~+0.005 from noise in either direction; the +0.003 bar is too low. Kaggle (~20k
  queries) is finer, but differences under ~0.001 there are also noise (e.g. T 0.5 vs 0.75).
- **Dev vs test, checked (no shift found):** dev gain +0.0050, bootstrap 95% CI [-0.0014, +0.0116]; the stem weight is
  stable over folds (+0.22 to +0.27). On test the feature behaves as on dev: 0.77 top-10 items replaced per query on
  both, same correlation with the other scores (bm25 0.69 / 0.69, ce 0.15 / 0.19), same query length. Its dev effect is
  all at the top-10 boundary: 23 golds from ranks 11-15 move in, 14 from the top-10 move out. Flipping ~1.9% of queries
  either way gives Kaggle noise of about +-0.002, so 0.81347 vs 0.81387 is consistent with a true effect near zero
  and with dev's estimate having been lucky.
- **Code:** `python3 src/bm25_variants.py`, then `python3 src/learned_fusion.py --stage3 ... --extra bm25_stem --test`.


## 16. Train-item bias on test (shift correction): rejected
- **Why:** the best test ranking puts a train item at rank 1 for 62.3% of queries (56.7% after the assignment), while
  dev over-predicts less (57.6% vs a true 50%) and the Kaggle exclusion test (5) suggested ~45% of test golds are train
  items. Test memory has 5 reviews per train item (dev simulation: 2), so the date / r2r features fire harder on test
  than the weights were fit for. Correction: subtract b from the fusion score of train items, on test only.
- **Dev (cost if there is no shift; overall / seen / unseen):** b -0.5 0.7528 / 0.838 / 0.696, -0.25 0.7566, 0 0.7594,
  +0.25 0.7592 / 0.800 / 0.732, +0.5 0.7574, +1.0 0.7462: b trades seen for unseen.
- **Kaggle (assignment T = 0.75):** b 0 0.81387, +0.24 0.81105, +0.56 0.80572, -0.25 0.81387 (same score, 6,101
  queries with a different top-10: a tie by chance). Demoting train items loses steadily, so the test over-prediction is not harmful: the ~45% from (5) was a lower bound (it counted stage-1
  top-10 hits only), and the true share of train-item golds in test is likely higher.

## 17. Candidate pool with data features (`src/pool.py`, `pool.sh`)
- **Why:** stage 1 picks each query's top-100 by text alone (BM25 + e5 fusion); the train-review features (date,
  has train reviews) and the one-query-per-item assignment were only used to re-rank inside it, so a gold the text
  missed could never come back. Dev R@100 0.934 was the ceiling of every later stage. (The top-1000 kept by
  candidates.py was never tuned, but holds the gold for 99.55% of dev, so it is no limit here.)
- **Pool:** a logistic regression over fused / BM25 / dense z, log fused rank, date and has-train re-orders the fused
  top-1000 (dev: 5-fold out of fold on the dev simulation; test: fit on all of dev). Pool = its top-200, plus items a
  soft assignment (Sinkhorn as in 12, T = 1, on the pool scores) lifts into the top-200, filled to 215 per query
  from the next ranks.
- **Dev recall of the pool (overall / seen / unseen):** stage 1 R@100 0.934 / 0.928 / 0.938, R@200 0.968; re-ordered
  R@100 0.945 / 0.963 / 0.933, R@150 0.968, R@200 0.979 / 0.986 / 0.974 (pool R@215 0.980). At R@100 the gold enters
  for 38 queries (35 seen) and leaves for 8. Test memory has 5 reviews per item (dev simulation 2), so date is
  sharper there.
- **Assignment in the pool:** no effect on dev (2,000 queries, few shared items); on test it changes 3.5 / 5.2 / 6.8
  candidates per query at 100 / 150 / 200 (T = 1), so it is added as a union (nothing removed), which cannot lower
  the pool's recall.
- **Scoring:** the saved models score the pool again with no training (stage 2 MiniLM, r2r, stage 3 bge), but only
  the (query, item) pairs missing from their plain runs (rerank.saved_pool_scores; checked against a fresh run with a
  stub model). Test keeps 99.8 of the plain top-100, so stage 2 scores ~115 new items per query.
- **Stage 2 alone on the pool (rerank.py CSV, a check of the reused + new scores):** dev R@10 0.6940 (plain dev
  queries, unweighted; per-review mean, w 0.5 as before); Kaggle 0.72132 vs 0.72011 on the plain top-100 (#07).
  Text alone barely moves: the new candidates are the ones the text ranked low; date / r2r come in at the fusion.
- **Fusion without stage 3 (12 features, logistic 5-fold, overall / seen / unseen):** plain top-100 0.7550 / 0.815 /
  0.715; pool 215 0.7478 / 0.833 / 0.691 (lgbm 0.7474). Seen gains, unseen loses more: for an unseen query the
  added candidates are train items pulled in by a chance date match, pure distractors (has train reviews -1.54).
  Kaggle (same setting as 13, no stage 3, no assignment): 0.79504 vs 0.79595, a tie within noise (dev said -0.007):
  test (5 memory reviews, more train-item golds) gains back on seen what dev loses on unseen.
- **Result (14 features + assignment T 0.75):** dev 0.7560 / 0.834 / 0.704 (plain 0.7594 / 0.814 / 0.723);
  Kaggle **0.81518** vs 0.81387 (+0.0013, within noise but the best so far; in run.sh via pool.sh). Seen gains what
  unseen loses on dev; on test (5 memory reviews, more train-item golds) the balance tips slightly positive.

## 18. Where the errors are, and cheap hypotheses (dev, CPU; scripts in the session scratchpad, not adopted yet)
- **Error split (final dev fusion):** 70% of the weighted loss is unseen queries (0.166 vs 0.074). Unseen: gold at
  ranks 11-50 for 18.3% (ordering problem); seen: gold outside the top-100 for 7.2% (pool problem, see 17).
- **Seen/unseen gate is the lever:** an oracle that knows whether the gold is a train-memory item (seen) and keeps
  only that group lifts dev R@10 0.7594 -> 0.8290 (seen 0.886, unseen 0.791). A query-level classifier from the fused
  scores (best date, best r2r, train share of the top-10, best train vs best non-train score) reaches AUC 0.837 and a
  mixture P(seen) P(item | seen) + P(unseen) P(item | unseen) only 0.7664: the gain depends on a sharper detector.
- **Date alone cannot detect seen queries on test:** the best date match among the top-300 memory candidates has the
  same distribution on test (5 query x 5 memory reviews) as on a no-twin null (dev queries vs train memory, same
  sizes): reviews of one item spread too widely (median span 612 days). Date helps only next to text.
- **Cheap features, each within dev noise (logistic, + one feature):** query context (date - query best +0.004,
  has-train x query best date +0.004), store name in the reviews (P(gold | named) 0.090 vs 0.009; +0.004),
  per-review z-normalized CE mean (+0.003), date likelihood ratio over the background review-date density (bw 90 d,
  +0.006), store-level date (none). All together: logistic 0.7626, LightGBM 0.7676 (+0.008).

## 19. Seen detection from the whole train memory (`src/seen_detect.py`): negative
- **Idea:** a seen test query has a twin train query (same item, other reviews). Each query review retrieves its 10
  nearest train reviews (e5-base-v2 zero-shot), one vote per review per item; twins should concentrate the votes. The
  top-5 voted items get a full review x review r2r matrix (1:1 matching, top-3 pairs, max, mean).
- **Null vs test (same sizes, 5 query x 5 memory reviews):** dev queries against the train-split memory have no twin
  by construction; test against all train_gold is a mix. Every statistic separates test from the null barely: AUC
  0.50-0.55 (best: r2r 1:1 match gap best-2nd 0.551); share of test above the null's 95th percentile 4-11% (5% by
  chance). With roughly 45% train-item golds, that bounds a detector built on them at AUC ~0.6.
- **Dev simulation:** the gold is the top-voted item for only 12.0% of seen queries (in the top 5: 24.8%), and the
  vote counts give AUC 0.30 (below chance) because seen queries keep 3 reviews and unseen 5: the simulation leaks
  seen-ness through review counts, so the dev gate classifier (AUC 0.837, 18) is optimistic.
- **Reading:** reviews of one item are not much closer to each other than to the best of 100,000 other reviews, so
  the oracle gate gain (+0.07, 18) is not reachable from review similarity; date and r2r help as local tie-breakers
  among candidates the text already found, not as detectors.

## 20. Stage 3 again: a long-context cross-encoder over the 5 reviews together (`stage3_modernbert.sh`)
- **Why:** on the same 50 candidates, bge-base alone (278M) ranks no better than MiniLM-L6 alone (22M): R@10 0.617 vs
  0.622, nDCG@10 0.441 vs 0.439, so a bigger per-review cross-encoder is not the lever. The bi-encoder gained ~9 points
  from reading the 5 reviews joined (2: 0.630 vs 0.537 split), but the joined cross-encoder (5) lost, because 76% of
  joined pairs exceed 512 tokens (median 700, p90 1,337; ModernBERT tokenizer, 2,000 test queries).
- **Model:** answerdotai/ModernBERT-base: masked language modeling only, 2T tokens of English web, code and papers,
  8,192-token context (model card and arXiv 2412.13663); no retrieval or QA training in the checkpoint.
- **Setting:** joined query + item text up to 1,536 tokens (5.8% of pairs cut), LambdaLoss, 7 negatives from each
  train query's fused top-30, 2 epochs, lr 3e-5; scores the pool fusion's top-30 (beyond 30, bge lifted 3% of golds
  at input ranks 31-50 and none below 50 into the top-10).
- **Cost:** training 4,500 steps (2 epochs) 4 h 50 min on the L4; dev scoring (60k pairs) 15 min.
- **Dev (pool, top-30 of the 12-feature fusion):** mixed into the input ranking (unweighted R@10) 0.7620 -> 0.7700 at
  weight 0.4 (alone 0.678). As a fusion feature with the 16 features of METHODS 21 (17 features): logistic 0.7648
  (seen 0.838 / unseen 0.716), LightGBM 0.7762 (0.823 / 0.745; the concat score takes 41% of its gain); +0.0114 and
  +0.0112 over the same models without it (0.7534, 0.7650).
- **Kaggle (logistic, + assign T=0.75):** 0.81992 (submission 30, +0.0099 over 28, matching dev's +0.0114; in
  run.sh until 31). Test scoring of the 596k joined pairs took about 3 h on the L4.
- **Kaggle (LightGBM fusion, + assign T=0.75):** 0.82384 (submission 31, +0.0039 over the logistic; dev +0.0114).
  Best so far, in run.sh. LightGBM gains from a strong new feature (as with bge), and on the 215-wide pool.

## 21. Context features in the learned fusion (`learned_fusion.py --context`)
- **Why:** golds at fusion ranks 11-30 (11% of dev) are mostly ranked top-10 by at least one single feature (79%), so
  the combination, not the evidence, is missing; golds at 31-50 (2.8%, 69% unseen) are mid-ranked by every text
  feature (median rank 38-47) and need new evidence (METHODS 20).
- **Features (CPU, no text model):** date minus the query's best date (is this the query's best-dated train item?),
  has train reviews x the query's best date (how seen the query looks), the item's store named in the reviews
  (generic stores excluded), and a date likelihood ratio (Gaussian density of the item's train-review dates, 90-day
  bandwidth, over the density of all review dates).
- **Dev (100 candidates, 5-fold):** 12 features 0.7550 -> 16: 0.7608 (seen 0.819, unseen 0.722); with bge 0.7594 ->
  0.7672. LightGBM over the same 16: 0.7568 (with bge it gained +0.015, without bge +0.002-0.006 over fold seeds).
- **Baseline without bge (12 features, pool 215, assign T=0.75):** Kaggle 0.80259 (submission 27; plain 100
  candidates with assign T=0.5 got 0.80481, so bge was worth about +0.013 on Kaggle).
- **Dev on the pool (215):** 12 features 0.7478 -> 16: logistic 0.7534 (0.835 / 0.699), LightGBM 0.7650 (0.819 /
  0.729): on the wider pool LightGBM leads, unlike on 100 candidates.
- **Kaggle with the 4 context features:** 0.81005 (submission 28, +0.0075 over 27; in run.sh). bge-free best.

## 22. More context-style features, and what limits the fusion (dev, 100 candidates, 16-feature base 0.7608)
- **Single additions, fold seeds 42 / 1 / 2 (base 0.7608 / 0.7614 / 0.7602), all within noise:**
  leaf-category agreement (TF-IDF classifiers: query reviews -> 500 leaf categories, top-1 0.68, top-5 0.92; item
  text -> category, 0.81; train items use their label) 0.7606 / 0.7574 / 0.7600; rating gap to the item's train
  reviews 0.7602 / 0.7588 / 0.7596; votes (single features ranking it top-10) 0.7644 / 0.7600 / 0.7664; RRF over
  features 0.7606 / 0.7572 / 0.7608; r2r minus the query's best 0.7604 / 0.7616 / 0.7596; stage 2 minus the
  query's best 0.7616 / 0.7610 / 0.7618; all six 0.7622 / 0.7610 / 0.7620; features x the query's best date (7
  products) 0.7600 / 0.7580 / 0.7604. The text models already carry the category; the logistic is saturated.
- **Learning curve (training queries per fold 400 / 800 / 1,600):** logistic 0.7576 / 0.7618 / 0.7611 (flat from
  ~800), LightGBM 0.7413 / 0.7529 / 0.7613 (+0.012, +0.008 per doubling, still rising). The fusion is short of
  queries with out-of-sample stage scores, not of features.
- **Re-simulating each dev query 2 or 4 times (other seen/unseen draws, held-out reviews; r2r dropped):** logistic
  0.7586 / 0.7592 / 0.7590, LightGBM 0.7563 / 0.7544 / 0.7574 for 1 / 2 / 4 versions: no gain, the extra rows share
  the same stage-1/2 scores. New queries are what helps (cross-fitting, proposed).

## 23. Experts, self-training on test, and the category quotas (dev, 100 candidates, 16-feature logistic 0.7608)
- **Experts by candidate type** (a second linear model for train-item candidates: every feature x has train
  reviews): 0.7600. Query-level experts need a seen/unseen gate, which is not detectable (METHODS 19); the
  has-train and context features already act as a soft gate.
- **Self-training on test:** a logistic fit on 4 dev folds labels test queries with its top-1 (dev precision of that
  top-1: 0.634 / 0.794 / 0.896 at top-1 softmax >= 0.3 / 0.5 / 0.7); refit on dev + those test queries.
  Logistic 0.7588 / 0.7584 / 0.7522, LightGBM 0.7584 / 0.7602 / 0.7552 (10,219 / 6,291 / 3,951 queries) vs
  0.7608 / 0.7622 without: worse. Confident queries are the ones the teacher already ranks right.
- **Category quotas:** train_gold has exactly 350 leaf categories x 20 queries, 100 x 35 and 50 x 190 (= 20,000);
  test has 19,858. Holding out half of each category, a TF-IDF query classifier gets top-1 0.628 / top-3 0.830;
  Sinkhorn-balancing its posteriors (T=0.5) to the known counts gives 0.702 / 0.881. Not yet tried on item ranking.
- **Category quotas on item ranking (dev 2,000 inside the held half of every category; 16-feature fusion + the
  category score log sum_c P(c | query) P(c | item), fold seeds 42 / 1 / 2):** first run, only the classifier's half
  of the items labeled: LightGBM 0.7616 -> 0.7711 balanced (plain 0.7636). That gain was an artifact: dev golds were
  never among the labeled items, so "labeled" meant "not the gold". Faithful run (every memory item labeled, as on
  test, where all train items have their category): logistic 0.7608 -> 0.7574 balanced (plain 0.7596), LightGBM
  0.7616 -> 0.7648 balanced (plain 0.7620), within noise. Balancing sharpens the query's category (0.635 -> 0.708) but
  the ranking already separates categories; the remaining errors are within a category. Not adopted.

## 24. Cross-fitting the stages, so the fusion learns from 18,000 more queries (`src/crossfit.py`)
- **Why:** the fusion is fit on the 2,000 dev queries only (train queries have in-sample stage scores); its LightGBM
  still gains +0.008 per doubling of queries (METHODS 22), while re-simulating the same queries does not help.
- **How:** the train split is halved (seed 42). Per half, e5 and MiniLM are fine-tuned on the other half with the
  production settings, then retrieve (BM25 + dense z-fusion, alpha 0.1) and score (per-review, top-100) this half:
  splits crossfit0 / crossfit1, scored by models that never saw them. A first-level LightGBM over the 14 features
  without r2r (each half simulated seen / unseen like dev; memory = train items outside the half) is fit on the
  18,000 queries and scores the plain top-100 of dev and test (`outputs/scores/crossfit_*.npz`). Its score enters the
  usual dev-fit fusion as one more feature (`learned_fusion.py --extra crossfit`), next to r2r and stage 3. The
  production models and their dev / test scores are unchanged.
- **Checks:** the first level alone on dev (fit only on cross-fitted queries, scored by half-data models, applied to
  full-model scores: the test situation) vs the dev-fit LightGBM; then the fusion with --extra crossfit.
- **Result:** see "24 (result)" below (Kaggle #32 logistic 0.82092, #33 LightGBM 0.82344 vs 0.82384: not adopted).

## 25. Contrastive word match among a query's own candidates (dev, 100 candidates, 16-feature base)
- **Why:** golds at ranks 11-20 (7.6% on the pool) may lose to near-identical variants; every feature scores each
  candidate alone, so none asks "does the review name what only this variant has?".
- **Feature:** sum over the item's words that the reviews use of log((k + 1) / (df + 0.5)), df counted among the
  query's top-k candidates by the fused score (k = 10, 20, 100), plus the count of matched words that at most 2 of
  the top-20 carry. Z-scored per query.
- **Result (R@10, fold seeds 42 / 1 / 2 mean; base logistic 0.7608, LightGBM 0.7616):** top-10 0.7606 / 0.7599,
  top-20 0.7617 / 0.7610, top-100 0.7607 / 0.7623, unique hits 0.7612 / 0.7617; golds at 11-20 stay at 7.5-7.8%.
  No gain: with METHODS 18 (a near-duplicate title in the top-10 as often for missed golds as for found ones), the
  misses are not mainly variants told apart by a word.

## 26. What the missed queries look like (dev, 16-feature logistic, 5-fold; data only, no model)
- **No catalog-order artifact:** train golds spread evenly over the 50k catalog positions (1,964-2,043 per 5k).
- **Little hubness on test (submission 31):** 45,334 distinct items over 19,858 top-10 lists; the most frequent item
  is in 28 lists, items in >= 20 lists take 0.6% of the slots. Top-1 still collides: 2,397 items are top-1 for 2+
  queries (4,980 queries), although each item is the gold of at most one test query.
- **Short reviews fail:** median words per review 62 for golds in the top-10 vs 49 at 11-20 and 52 at 21-100; R@10 by
  length quartile 0.713 / 0.738 / 0.802 / 0.831. Rating, helpful votes and the review date span barely differ. The
  misses are queries with little text, which no per-pair text model can fix; evidence from outside the pair (other
  queries through the one-to-one assignment, dates) is what remains.
- **Context-aware ranker (Pobrotyn et al. 2020, arXiv 2005.10084) on the 16 features:** per-candidate MLP (32 units,
  missing-value flags) + 2 self-attention layers over the query's 100 candidates, softmax loss on the gold, 40
  epochs, 5-fold, fold seeds 42 / 1 / 2: 0.7672 / 0.7642 / 0.7666 (mean 0.7660); the same network without attention
  0.7654 / 0.7670 / 0.7598 (0.7641); logistic 0.7608, LightGBM 0.7616. The listwise softmax network is a slightly
  better combiner (+0.003 to +0.005, near the noise); attention between candidates adds +0.002, within noise,
  in line with the misses lacking evidence rather than lacking comparison.

## 27. Assignment extensions, tuned on the cross-fitted halves (`assign.py --halves`, result pending)
- **Why:** each item is gold for at most one test query (#12), but T=0.75 was picked on Kaggle alone: dev's 2,000
  queries collide too rarely to measure the assignment. crossfit.py's two 9,000-query halves collide almost as often as
  test, and their out-of-fold first-level scores (`crossfit_oof{0,1}.npz`, fit on the other half) are not in-sample.
- **Options:** `--temperature auto` (T maximizing the gold's softmax likelihood on dev, per fusion model); `--none S`
  (each query keeps S of its mass on "gold not here", which no capacity limits, so unsure queries push others less);
  `--iterations N`; `--cap-train` / `--cap-other` (item capacity). The halves grid searches T scale, none, iterations.
- **Capacities are not tuned on the halves:** there gold is ~33% of the memory items and ~12% of the rest, on test ~45%
  and ~36%, so the halves would favor cutting both. Kaggle only.
- **Check:** on a stand-in (dev split in two) the grid ran end to end; the numbers were meaningless (1,000 queries, and
  memory items were never gold there).

## 28. Stronger or second cross-encoders for an ensemble (eligibility by model card, 2026-12-12; result pending)
- **Eligible** (training data documented, no Amazon named): ModernBERT-large (same MLM data as base, 395M, 8,192
  tokens, arXiv 2412.13663); DeBERTa-v3-base/large (160GB DeBERTa-V2 data, ELECTRA-style RTD; 512-token pretraining, too
  short for the 5-review concat form); e5-large-v2 (CCPairs + MS MARCO/NQ/NLI; stage 1, not the bottleneck at R@215
  0.980); ms-marco-MiniLM-L12-v2, ms-marco-electra-base (MS MARCO; per-review, MiniLM-L6's role).
- **Not eligible:** gte-modernbert-base (its GTE lineage's pretraining names Amazon reviews and Amazon QA); nomic /
  lightonai modernbert-embed (training mixture not verifiable from the cards: TA rule, not used).
- **Planned runs, each gated on dev before test scoring:** (a) the existing ModernBERT checkpoint on the top-50 instead
  of top-30 (golds at 31-50, ~4% of dev, get no stage-3 score now; no training); (b) a second ModernBERT-base on the
  reviews in reverse order (`rerank.py --review-order reverse`: a different view and seed of the strongest feature,
  run name `..._rev`); (c) ModernBERT-large, same setting (A100 only: ~3x the base's cost and memory).
- **First halves grid** (first-level out-of-fold scores, 2 x 9,000 queries, 100 candidates; not comparable with the
  pipeline's dev R@10): no assignment 0.7376; likelihood-fit T 0.968 0.7400; T x0.5 0.7425 (300 iterations 0.7430);
  none 0.05 / 0.2 lower at every T (0.7402 / 0.7387 at x0.5). So: sharper than the likelihood T, no "not here" mass,
  iterations do not matter. Second grid: T x0.15-0.7.
- **Second halves grid:** T x0.15 0.7415, x0.25 0.7419, x0.35 0.7422, x0.5 0.7425, x0.7 0.7418 (no assignment
  0.7376): flat from x0.25 to x0.7. The final LightGBM fusion (+context +ModernBERT +crossfit) fits T 0.968 on dev,
  so Kaggle's T=0.75 is x0.77, within 0.0007 of the best. **Conclusion:** the assignment's gain (+0.005 on the halves)
  is already taken at T=0.75; calibration, the "not here" mass and iterations add nothing. Capacities stay untested.

## 24 (result). Cross-fitting
- GPU stage on SageMaker L4: stage 2 R@10 on a held half 0.6756 (dev ~0.70: MiniLM fit on 9,000 queries, not 18,000).
- First level alone (18,000 cross-fitted queries, 14 features, no r2r), plain 100 dev candidates: R@10 0.7620, level
  with the dev-fit 16-feature fusion with r2r (0.7608 logistic / 0.7616 LightGBM).
- As an 18th feature of the final fusion (pool 215, +context +ModernBERT): logistic 0.7648 -> 0.7674, LightGBM
  0.7762 -> 0.7730 (both within noise). **Kaggle #32: 0.82092.** By top-1 overlap the submitted file is the
  logistic one (0.846 with #30 logistic, 0.750 with #31 LightGBM; #30 vs #31 is 0.739), so logistic 0.81992 ->
  0.82092 (+0.0010, noise; dev +0.0026), confirmed by checksum. **LightGBM #33: 0.82344 vs #31 0.82384 (-0.0004,
  noise). Not adopted:** ~5 GPU hours for no gain; the cross-fitted score re-combines stage-1/2 scores the fusion
  already has. The
  halves remain useful as the assignment bench (#27).
- **Kaggle #34:** #31's fusion (LightGBM, +context +ModernBERT) with T = 0.5 x its dev-fit T: **0.82697 vs 0.82384 at
  T 0.75 (+0.0031), adopted** (run.sh). Larger than the halves' +0.0007: test's 19,858 queries collide more than a
  9,000-query half, so sharper assignment pays more there.

## 29. Domain-adaptive MLM pretraining of ModernBERT before stage 3 (`src/dapt.py`, Kaggle 0.84822, adopted)
- **Why:** ModernBERT-base was pretrained on web, code and papers; reviews and catalog text are another register, and
  the 99,000 test reviews are text no stage has read yet. Gururangan et al. 2020 ("Don't Stop Pretraining"): MLM on
  in-domain / task text before fine-tuning helps, most when labels are few (here 18,000 labeled queries, so the gain is
  expected smaller). It is also a second, differently initialized ModernBERT for an ensemble (replaces #28's plan b).
- **Rules:** provided data only; the PDF: "You may use all provided data during training, including the reviews in
  test_queries.json." No labels: review sets and items are separate sequences, nothing links a query to its item.
- **Data:** every query's 5 reviews joined (train_gold 20,000 incl. dev, test 19,858; dev in as test is, so dev stays
  faithful) and every catalog item (50,000): 89,858 sequences, 26.2M words (~34M tokens); 1% held out.
- **Setting:** ModernBERT-base, 30% masking (its own), 1,024 tokens, 1 epoch, lr 1e-4 (warmup 6%, linear), batch 32,
  bf16 on L4/A100; batch 8 x 4 accumulation and logits only at masked tokens (sparse_prediction: batch 16 ran out of
  memory at step 0). Check: held-out MLM loss before vs after (must fall). Then METHODS 20's recipe unchanged with
  `--reranker modernbert-dapt`; compared alone (vs 0.7762) and together with the current ModernBERT (ensemble).
- **Plan (a) result, ModernBERT on the top-50** (same checkpoint, no training): alone 0.6525 (top-30 0.678), best mix
  with the first fusion 0.7695 at w 0.1 (top-30 0.7700 at w 0.4); in the final fusion (pool, +context): logistic
  0.7648 -> 0.7688, LightGBM 0.7762 -> 0.7756. Within noise: the golds it newly scores at ranks 31-50 come with more
  confusers. **Not adopted** (test scoring not run). Golds at 11-30 already have a ModernBERT score; they need a
  better ModernBERT, not a wider one.
- **Result (dev):** held-out MLM loss 1.9128 -> 1.6164 (perplexity 6.77 -> 5.04). Stage 3 with the DAPT checkpoint:
  best mix with the first fusion 0.7950 at w 0.6 (plain ModernBERT 0.7700 at w 0.4). Final fusion (pool, +context, 17
  features with DAPT in place of ModernBERT): logistic 0.7952, LightGBM 0.7950 (vs 0.7648 / 0.7762), about +0.019, three
  times the dev resolution. Both ModernBERTs together (18 features): logistic 0.7946, LightGBM 0.7932: the plain one adds
  nothing (DAPT takes 65% of LightGBM's gain). Test: DAPT alone, LightGBM fusion, assignment at half the fit T.
- **Kaggle #35: 0.84822** (vs #34 0.82697, +0.021, as large as the dev gain): DAPT ModernBERT alone, LightGBM fusion,
  assignment at T 0.484 (= 0.5 x the fit 0.968; top-1 changed for 15.4%). Top-1 agrees with #34 on 64.3%. **Adopted**,
  run.sh updated (dapt.py before the stage-3 training).
