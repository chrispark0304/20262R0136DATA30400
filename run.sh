#!/usr/bin/env bash
# Reproduces the best Kaggle submission (per-review MiniLM-L6 cross-encoder, LambdaLoss, + review-date and
# review-to-review bonuses on train items, Kaggle 0.76472).
# Data must be in data/ (see README.md). GPU needed (tested on an NVIDIA L4); every step fixes seed 42.
set -euo pipefail
cd "$(dirname "$0")"

python3 src/bm25.py                                      # baseline, outputs/bm25.csv
python3 src/dense.py --model e5 --train                  # fine-tuned bi-encoder, checkpoints/dense_e5_ft
python3 src/candidates.py --model e5                     # BM25 + dense fused top-1000, outputs/candidates/
python3 src/rerank.py --train --loss lambda --query-form per-review --test   # outputs/rerank_minilm6_per-review_lambda.csv
python3 src/review_match.py --train --loss lambda --test  # + review-date and review-to-review bonuses on train items
                                                         # (checkpoints/r2r_minilm6_lambda), outputs/bonus_r2r_minilm6_lambda+date.csv

cp outputs/bonus_r2r_minilm6_lambda+date.csv outputs/2025320061_final.csv
echo "final submission: outputs/2025320061_final.csv"
