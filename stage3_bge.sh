#!/usr/bin/env bash
# Stage 3 on one GPU (roughly 18-21 h on an NVIDIA L4): bge-reranker-base fine-tuned like stage 2 (per-review,
# LambdaLoss, 7 negatives from each train query's fused top-50), then it scores the learned fusion's top-50 on dev
# (~1 h) and test (~9 h). Its scores go into the fusion as features afterwards (on the Mac, CPU):
#     python3 src/learned_fusion.py --stage3 bge_per-review_lambda_top50-of-fusion_logistic [--stage3-depth 30] --test
# Needs data/, outputs/candidates/{train,dev,test}.npz and outputs/scores/fusion_logistic_{dev,test}.npz
# (src/learned_fusion.py --test). If the runtime drops during scoring, rerun the last command with
# --reranker checkpoints/rerank_bge_per-review_lambda_top50-of-fusion_logistic and without --train: finished parts are reused.
# Run: nohup bash stage3_bge.sh > outputs/log_stage3_bge.txt 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"

# a few minutes on random candidates: model download, training and scoring work before the long run starts
python3 src/rerank.py --reranker bge --train --loss lambda --query-form per-review --negatives 7 --smoke
rm -rf checkpoints/rerank_bge_per-review_lambda_smoke

python3 src/rerank.py --reranker bge --train --loss lambda --query-form per-review --depth 50 --negatives 7 \
    --rerank-on fusion_logistic --rerank-on-method fusion --rerank-on-w 1.0 --test
echo "stage 3 done: outputs/scores/bge_per-review_lambda_top50-of-fusion_logistic_{dev,test}.npz"
