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

```bash
bash run.sh
```

Outputs go to `outputs/`. Each method writes its own CSV (e.g. `outputs/bm25.csv`) and prints its Recall@10 on a local dev set (2,000 instances held out from `train_gold.json`, seed 42).
For Kaggle, upload the file as `2025320061_final.csv`.

## Files

| File | Purpose |
|---|---|
| `src/data.py` | Data loading, text building, dev split, Recall@10, submission writer |
| `src/bm25.py` | BM25 baseline (query = 5 concatenated reviews, document = title + store + features + description) |
| `src/dense.py` | Dense bi-encoder: zero-shot, or fine-tuned with in-batch-negative list-wise loss (`--train`). `--split-reviews` encodes each review separately and averages the 5 vectors; `--aggregator attention` adds a self-attention layer over the 5 review vectors |

Dense experiments (GPU):

```bash
for m in minilm contriever e5 bert; do python3 src/dense.py --model $m --train 2>&1 | tee outputs/log_dense_$m.txt; done
```

## Results

| Method | Dev Recall@10 | Kaggle Recall@10 |
|---|---|---|
| BM25 | 0.3325 | 0.36367 |
| Dense e5-base-v2, fine-tuned (concat query) | 0.6300 | 0.64407 |
| BM25 + dense, parallel z-score fusion (BM25 weight 0.1) | 0.6415 | 0.65605 |
| + cross-encoder rerank (MiniLM-L6 fine-tuned, per-review, logsumexp, mixed w 0.5) | 0.6955 | 0.71608 |

## LLM usage

No external LLM API calls so far.
