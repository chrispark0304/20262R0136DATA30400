#!/usr/bin/env bash
# Reproduces the best Kaggle submission (per-review MiniLM-L6 cross-encoder, LambdaLoss, review-date and
# review-to-review features on train items, combined by a logistic regression fit on dev, re-run by pool.sh on a
# 215-candidate pool re-ordered with the review-date features, then a soft one-query-per-item assignment over all test
# queries; METHODS 21 context features: Kaggle 0.81005; METHODS 20 ModernBERT over the 5 reviews joined on the
# fusion's top-30, one more fusion feature: Kaggle 0.81992 (logistic), 0.82384 with the LightGBM fusion; METHODS 27 assignment at half the T fit on dev:
# Kaggle 0.82697; METHODS 29 the same ModernBERT recipe started from a checkpoint MLM-pretrained on our reviews and
# items: Kaggle 0.84822). bge-reranker-base (stage 3, METHODS 13) is not used: its card does not document the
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
python3 src/dapt.py                                        # METHODS 29, GPU ~1 h: MLM on reviews + items
MB=modernbert-dapt_concat_lambda_ep2_top30-of-fusion_logistic   # METHODS 20 recipe, GPU: training ~5 h, scoring ~3 h
python3 src/rerank.py --reranker modernbert-dapt --train --loss lambda --query-form concat --depth 30 --negatives 7 \
    --max-len 1536 --train-batch 8 --epochs 2 --lr 3e-5 --rerank-on fusion_logistic --rerank-on-method fusion \
    --rerank-on-w 1.0 --dev-candidates dev_pool --test-candidates test_pool --test
python3 src/learned_fusion.py --pool --context --stage3 $MB --test                   # CPU
RUN="fusion_lgbm+context+$MB"                                                        # LightGBM fusion
FIT=$(python3 src/assign.py --pool --run "$RUN" --temperature auto --test | awk '/test temperature/ {print $3}')
T=$(python3 -c "print(round($FIT * 0.5, 3))")   # half the T fit on dev (METHODS 27; 0.484 for #35)
python3 src/assign.py --pool --run "$RUN" --test --temperature $T
cp "outputs/assign_${RUN}_T${T}_pool.csv" outputs/2025320061_final.csv
echo "final submission: outputs/2025320061_final.csv"
