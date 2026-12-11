#!/usr/bin/env bash
# METHODS 20: a long-context cross-encoder that reads the 5 reviews together. ModernBERT-base (MLM only, 8,192
# tokens) fine-tuned like stage 3 (LambdaLoss, 7 negatives from each train query's fused top-30) on the joined
# query (pairs up to 1,536 tokens: 5.8% are cut, vs 76% at 512), then it scores the pool fusion's top-30 on dev.
# Step 1 (this script) stops after dev; if the fusion gains on dev, step 2 scores test (dev parts are reused):
#     python3 src/rerank.py --reranker checkpoints/rerank_modernbert_concat_lambda_ep2_top30-of-fusion_logistic \
#         --query-form concat --depth 30 --max-len 1536 --rerank-on fusion_logistic --rerank-on-method fusion \
#         --rerank-on-w 1.0 --dev-candidates dev_pool --test-candidates test_pool --test
# Needs transformers >= 4.48, outputs/candidates/{train,dev_pool,test_pool}.npz, outputs/scores/fusion_logistic_dev_pool.npz
# (pool.sh). Run: nohup bash stage3_modernbert.sh > outputs/log_modernbert.txt 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"
python3 -c "import transformers as t; v = tuple(map(int, t.__version__.split('.')[:2])); assert v >= (4, 48), t.__version__"

# a few minutes on random candidates: download, training and scoring work before the long run
python3 src/rerank.py --reranker modernbert --train --loss lambda --query-form concat --negatives 7 --max-len 1536 \
    --train-batch 8 --smoke
rm -rf checkpoints/rerank_modernbert_concat_lambda_smoke

python3 src/rerank.py --reranker modernbert --train --loss lambda --query-form concat --depth 30 --negatives 7 \
    --max-len 1536 --train-batch 8 --epochs 2 --lr 3e-5 \
    --rerank-on fusion_logistic --rerank-on-method fusion --rerank-on-w 1.0 --dev-candidates dev_pool
python3 src/learned_fusion.py --pool --context --stage3 modernbert_concat_lambda_ep2_top30-of-fusion_logistic
                                                         # dev only: compare with pool.sh's --context fusion
echo "modernbert dev done: outputs/scores/modernbert_concat_lambda_ep2_top30-of-fusion_logistic_dev_pool.npz"
