#!/usr/bin/env bash
# METHODS 17 on one GPU: the candidate pool with data features (src/pool.py, 215 per query instead of the fused
# top-100), then every scoring stage again on it with the saved models (no training). Each stage scores only the
# (query, item) pairs missing from its plain run's saved scores, so the plain-run files below should be present.
# Needs data/, checkpoints/{rerank_minilm6_per-review_lambda, r2r_minilm6_lambda,
# rerank_bge_per-review_lambda_top50-of-fusion_logistic}, outputs/candidates/{dev,test}.npz and, for the reuse,
# outputs/scores/{minilm6_per-review_lambda_{dev,test}, r2r_minilm6_lambda_{dev_sim,test},
# bge_per-review_lambda_top50-of-fusion_logistic_{dev,test}}.npz. A dropped run resumes from saved parts: rerun.
# Run: nohup bash pool.sh > outputs/log_pool.txt 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"
BGE=bge_per-review_lambda_top50-of-fusion_logistic
for f in checkpoints/rerank_minilm6_per-review_lambda checkpoints/r2r_minilm6_lambda checkpoints/rerank_$BGE \
         outputs/candidates/dev.npz outputs/candidates/test.npz; do
    [ -e "$f" ] || { echo "missing $f"; exit 1; }
done
for f in minilm6_per-review_lambda_dev minilm6_per-review_lambda_test r2r_minilm6_lambda_dev_sim r2r_minilm6_lambda_test \
         ${BGE}_dev ${BGE}_test; do
    [ -e "outputs/scores/$f.npz" ] || echo "warning: no outputs/scores/$f.npz, that stage scores every pair (slower)"
done

python3 src/pool.py                                       # CPU, ~1 min: outputs/candidates/{dev,test}_pool.npz
python3 src/rerank.py --reranker checkpoints/rerank_minilm6_per-review_lambda --query-form per-review --depth 215 \
    --dev-candidates dev_pool --test-candidates test_pool --test                     # stage 2
python3 src/review_match.py --model checkpoints/r2r_minilm6_lambda --pool --test --test-depth 50   # review-to-review
python3 src/learned_fusion.py --pool --test                                         # CPU
python3 src/rerank.py --reranker checkpoints/rerank_$BGE --query-form per-review --depth 50 \
    --rerank-on fusion_logistic --rerank-on-method fusion --rerank-on-w 1.0 \
    --dev-candidates dev_pool --test-candidates test_pool --test                     # stage 3
python3 src/learned_fusion.py --pool --stage3 $BGE --test                           # CPU
python3 src/assign.py --pool --run "fusion_logistic+$BGE" --test --temperature 0.75  # CPU
echo "done: outputs/assign_fusion_logistic+${BGE}_T0.75_pool.csv"
