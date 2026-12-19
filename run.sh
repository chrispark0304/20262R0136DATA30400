#!/usr/bin/env bash
# Reproduces the best Kaggle submission (per-review MiniLM-L6 cross-encoder, LambdaLoss, review-date and
# review-to-review features on train items, combined by a logistic regression fit on dev, re-run by pool.sh on a
# 215-candidate pool re-ordered with the review-date features, then a soft one-query-per-item assignment over all test
# queries; METHODS 21 context features: Kaggle 0.81005; METHODS 20 ModernBERT over the 5 reviews joined on the
# fusion's top-30, one more fusion feature: Kaggle 0.81992 (logistic), 0.82384 with the LightGBM fusion; METHODS 27 assignment at half the T fit on dev:
# Kaggle 0.82697; METHODS 29 the same ModernBERT recipe started from a checkpoint MLM-pretrained on our reviews and
# items: Kaggle 0.84822; METHODS 30 era / memory-BM25 features (src/era_memory.py): Kaggle 0.85869 on Colab;
# METHODS 31 that ModernBERT scoring the top-50 instead of the top-30, and the z-sum of the logistic and LightGBM
# fusions: Kaggle 0.86997; the top-80 instead (rerank.py --reuse takes the top-50 scores when they exist): 0.88004 with
# src/tier_prior.py, which replaces the plain assignment: train_gold has 20 / 35 / 190 queries per leaf category, test
# about 40 in every one, so a train item's odds of being a test gold depend on its category (estimated from train labels
# and the model's test predictions, no test labels); scores get that log-odds shift and the 20-count categories' train
# items are filled to one query each, and every train item's odds x0.7 (1.0: 0.87924); plain assignment on the same scores: 0.86997 for top-50). bge-reranker-base (stage 3, METHODS 13) is not used: its card does not document the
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
STAGE3="--query-form concat --max-len 1536 --rerank-on fusion_logistic --rerank-on-method fusion --rerank-on-w 1.0
        --dev-candidates dev_pool --test-candidates test_pool"
python3 src/rerank.py --reranker modernbert-dapt --train --loss lambda --depth 30 --negatives 7 \
    --train-batch 8 --epochs 2 --lr 3e-5 $STAGE3                                      # trained on the top-30
python3 src/rerank.py --reranker checkpoints/rerank_$MB --depth 80 $STAGE3 --test     # scores the top-80, ~8 h
python3 src/era_memory.py                                                            # METHODS 30, CPU ~7 min
python3 src/learned_fusion.py --pool --context --stage3 ${MB}_top80-of-fusion_logistic \
    --extra era_gap --extra mem_bm25 --extra mem_only --test                         # CPU; fusion_ens = z logistic + z lgbm
RUN="fusion_ens+context+${MB}_top80-of-fusion_logistic+era_gap+mem_bm25+mem_only"
# category-tier prior (strength 1.0) + fill, then the assignment at half the dev-fit T (METHODS 27; T 0.740 for #46)
python3 src/tier_prior.py --run "$RUN" --out outputs/2025320061_final.csv
echo "final submission: outputs/2025320061_final.csv"
