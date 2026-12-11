#!/usr/bin/env bash
# Reproduces the best Kaggle submission (per-review MiniLM-L6 cross-encoder, LambdaLoss, review-date and
# review-to-review features on train items, combined by a logistic regression fit on dev, re-run by pool.sh on a
# 215-candidate pool re-ordered with the review-date features, then a soft one-query-per-item assignment over all test
# queries: Kaggle pending). bge-reranker-base (stage 3, METHODS 13) is not used: its card does not document the
# training data, and the TA ruled on 2026-12-11 that such checkpoints must not be used.
# Data must be in data/ (see README.md). GPU needed (tested on an NVIDIA L4); every step fixes seed 42.
set -euo pipefail
cd "$(dirname "$0")"

python3 src/bm25.py                                      # baseline, outputs/bm25.csv
python3 src/dense.py --model e5 --train                  # fine-tuned bi-encoder, checkpoints/dense_e5_ft
python3 src/candidates.py --model e5                     # BM25 + dense fused top-1000, outputs/candidates/
python3 src/rerank.py --train --loss lambda --query-form per-review --test   # outputs/rerank_minilm6_per-review_lambda.csv
python3 src/review_match.py --train --loss lambda --test  # + review-date and review-to-review bonuses on train items
                                                         # (checkpoints/r2r_minilm6_lambda), outputs/bonus_r2r_minilm6_lambda+date.csv
python3 src/learned_fusion.py --test                     # logistic fusion of all stage scores (CPU), outputs/fusion_logistic.csv
bash pool.sh                                             # METHODS 17: same models on a date-aware 215-candidate pool,
                                                         # then the one-query-per-item assignment (Sinkhorn, CPU)
cp "outputs/assign_fusion_logistic+context_T0.75_pool.csv" outputs/2025320061_final.csv
echo "final submission: outputs/2025320061_final.csv"
