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
- **Result:** pending. Also measures the union of both top-100 lists (ceiling for a parallel pool).
- **Code:** `src/candidates.py` (also saves top-1000 per method for train/dev/test for reranking)

## 6. Late-interaction reranker (ColBERT-style MaxSim) — planned
- **Structure:** token-level vectors (projected to 128 dims); score = sum over review tokens of the max similarity to
  any item token. Reviews and item encoded separately, so no 512-token cut on the query.
  Reranks first-stage top-100. Init from e5 fine-tuned vs colbert-ir/colbertv2.0 (model card to be checked).
- **Why:** 29.6% of gold items sit at ranks 11-100 of e5; a cross-encoder would need reviews + item in 512 tokens.
- **Result:** not started.
