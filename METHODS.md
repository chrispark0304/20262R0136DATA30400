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
- **Bottleneck:** query-to-query similarity quality (e5 fine-tuned only for query-to-item), not the combination rule.
  Next: reranker ceiling R@100 when neighbours join the top-100 candidate pool; then better query-to-query
  similarity (review-level 5x5 matching, or an encoder trained on train reviews split 2/3 of the same item).
- **Kaggle:** insertion (first stage only) pending.
- **Code:** `src/knn.py`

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
  - ensemble BCE + RankNet (equal-weight mean of z-scored scores, `--ensemble`): alone logsumexp 0.6245 (+1.2 over
    the better single), mixed best 0.6930 (w 0.5), below BCE alone mixed (0.6955). The two cross-encoders differ a
    little, but mixing with the first stage already supplies that complementary signal: same model, different
    loss is not diverse enough to justify 2x test inference.
  - Fine-tuning lifts the cross-encoder alone by ~16-26 points, but it only beats the first stage when mixed with it:
    the two make different errors.
- **Cost:** per-review test reranking is 19,858 x 100 x 5 = 9.9M pairs, ~6.5 h on the L4 in fp32 (~400 pairs/s);
  inference now runs under fp16 autocast.
- **Kaggle:** per-review BCE, logsumexp, w 0.5: **0.71608** (fused first stage 0.65605; dev gain +5.4 -> Kaggle
  +6.0, so the dev-picked w did not overfit). RankNet / LambdaLoss, larger models (electra-base, e5_ft init) pending.
- **Code:** `src/rerank.py --train --loss {bce,ranknet,lambda} --query-form {concat,per-review} [--test]`

## 8. Feature-based learning-to-rank (LambdaMART) — planned
- **Structure:** gradient-boosted trees (LightGBM lambdarank) over per-candidate features: BM25 / dense / reranker
  scores and ranks, item text length, empty description, ...
- **Why:** combine all stages with weights learned for Recall, instead of hand-tuned fusion.
- **Caveat:** first-stage models were fine-tuned on the train queries, so train-query features are over-confident;
  fit on dev with cross-validation instead.
