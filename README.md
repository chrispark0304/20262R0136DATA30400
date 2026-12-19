# DATA304 Final Project: Which Product Are These Reviews About?

Given five reviews of one product, return the top-10 product IDs from a 50,000-product catalog (metric: Recall@10).

## Setup

Python 3.10+ (tested on SageMaker conda_pytorch, Python 3.10, NVIDIA L4).

```bash
pip install -r requirements.txt
```

Place the provided files in `data/` (not included in this repository):

```
data/
├── catalog.json
├── train_gold.json
├── test_queries.json
└── category_taxonomy.txt
```

## Run

Download the trained models and the final fusion scores (too large for GitHub) and put the two folders in the repository root, so that `checkpoints/` and `outputs/scores/` are filled:

**[Google Drive: `DATA304_models` (`checkpoints/` and `outputs/scores/`)](https://drive.google.com/drive/folders/1lvrDEkXPw4TwyBhpsXlDcrZLRUw4a413)**

| Downloaded file | Used for |
|---|---|
| `checkpoints/dense_e5_ft` | Retrieval: fine-tuned E5-base-v2 bi-encoder |
| `checkpoints/rerank_minilm6_per-review_lambda` | Reranker A: MiniLM-L6 cross-encoder |
| `checkpoints/dapt_modernbert-base` | ModernBERT-base after masked-language-model training on the provided text |
| `checkpoints/rerank_modernbert-dapt_concat_lambda_ep2_top30-of-fusion_logistic` | Reranker B: fine-tuned ModernBERT |
| `outputs/scores/fusion_ens+...top80...{dev,test}_pool.npz` | Final fusion scores |

The review-to-review model is in this repository (`checkpoints/r2r_minilm6_lambda`).

**1. Best Kaggle submission from the saved fusion scores** (CPU, about 1 minute):

```bash
python3 src/tier_prior.py --out outputs/2025320061_final.csv --run "fusion_ens+context+modernbert-dapt_concat_lambda_ep2_top30-of-fusion_logistic_top80-of-fusion_logistic+era_gap+mem_bm25+mem_only"
```

This gives exactly the submitted file (Kaggle 0.88004).

**2. Everything from scratch**, training included (one GPU, about a day):

```bash
bash run.sh
```

Every step fixes seed 42, but retraining or another GPU moves the Kaggle score by about 0.001-0.002.

Both write the submission to `outputs/2025320061_final.csv`. Each earlier method also writes its own CSV to `outputs/` and prints its Recall@10 on a local dev set (2,000 instances held out from `train_gold.json`, seed 42).

## Files

| File | Purpose |
|---|---|
| `src/data.py` | Data loading, text building, dev split, Recall@10, submission writer |
| `src/bm25.py` | BM25 baseline (query = 5 concatenated reviews, document = title + store + features + description) |
| `src/dense.py` | Dense bi-encoder: zero-shot, or fine-tuned with in-batch-negative list-wise loss (`--train`). `--split-reviews` encodes each review separately and averages the 5 vectors; `--aggregator attention` adds a self-attention layer over the 5 review vectors |

| `src/candidates.py`, `src/pool.py` | BM25 + dense top-1000; the 215-item candidate pool |
| `src/rerank.py` | Cross-encoder training and scoring (Rerankers A and B) |
| `src/dapt.py` | Masked-language-model training of ModernBERT on the provided text |
| `src/review_match.py` | Review-date and review-to-review features from training reviews |
| `src/era_memory.py` | Predicted review year and BM25 over training reviews |
| `src/learned_fusion.py` | Logistic regression + LightGBM LambdaRank fusion |
| `src/tier_prior.py`, `src/assign.py` | Category-tier prior and one-query-per-item assignment (final step) |
| `src/expand_items.py` | GPT-4o mini item phrases (experiment, not in the final system) |
| `METHODS.md` | Experiment log |

## Results

| Method | Dev Recall@10 | Kaggle Recall@10 |
|---|---|---|
| BM25 | 0.3325 | 0.36367 |
| Dense e5-base-v2, fine-tuned (concat query) | 0.6300 | 0.64407 |
| BM25 + dense, parallel z-score fusion (BM25 weight 0.1) | 0.6415 | 0.65605 |
| + cross-encoder rerank (MiniLM-L6, per-review, pointwise BCE) | 0.6955 | 0.71608 |
| + cross-encoder rerank (MiniLM-L6, per-review, listwise LambdaLoss) | 0.6915 | 0.72011 |
| + evidence from training reviews, logistic fusion | 0.7550* | 0.79595 |
| + one query per item, 215-item pool, context features | 0.7534* | 0.81005 |
| + ModernBERT over the five reviews jointly, LightGBM fusion | 0.7762* | 0.82697 |
| + ModernBERT pretrained on the provided text | 0.7950* | 0.84822 |
| + era / training-review BM25 features, top-50, logistic + LightGBM | 0.8190* | 0.86997 |
| + category-tier prior and fill | - | 0.87732 |
| + ModernBERT scores the top 80 | 0.8228* | 0.87924 |
| **+ training items' odds x 0.7 (final)** | - | **0.88004** |

\* Dev simulation with training reviews for 40% of the weight; not comparable with the rows above.

## LLM usage

- **GPT-4o mini:** 647 API calls (limit 1,000), on catalog text only, to write search phrases for items (`src/expand_items.py`). No review text was sent. The phrases are **not used in the final system**.
- **Prompts and outputs:** every request and response is in `llm_log/{v1,v2,v3}/`, one JSON file per call. The merged phrases are in `expansions/`.
