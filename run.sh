#!/usr/bin/env bash
# Reproduces the best Kaggle submission (per-review MiniLM-L6 cross-encoder, LambdaLoss, review-date and
# review-to-review features on train items, combined by a logistic regression fit on dev; stage 3 bge-reranker-base on
# its top-50 added as two more features; then a soft one-query-per-item assignment over all test queries: Kaggle 0.81387;
# then pool.sh re-runs it on a 215-candidate pool re-ordered with the review-date features: Kaggle 0.81518).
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
python3 src/rerank.py --reranker bge --train --loss lambda --query-form per-review --depth 50 --negatives 7 \
    --rerank-on fusion_logistic --rerank-on-method fusion --rerank-on-w 1.0 --test   # stage 3, GPU
                                                         # (hours, see stage3_bge.sh), outputs/scores/bge_..._{dev,test}.npz
python3 src/learned_fusion.py --stage3 bge_per-review_lambda_top50-of-fusion_logistic --test   # 14 features (CPU)
python3 src/assign.py --run "fusion_logistic+bge_per-review_lambda_top50-of-fusion_logistic" --test --temperature 0.75
                                                         # one query per item (Sinkhorn, CPU)

bash pool.sh                                             # METHODS 17: same models on a date-aware 215-candidate pool
cp "outputs/assign_fusion_logistic+bge_per-review_lambda_top50-of-fusion_logistic_T0.75_pool.csv" outputs/2025320061_final.csv
echo "final submission: outputs/2025320061_final.csv"
