#!/usr/bin/env bash
# METHODS 17 on one GPU: the candidate pool with data features (src/pool.py, 215 per query instead of the fused
# top-100), then every scoring stage again on it with the saved models (no training). Each stage scores only the
# (query, item) pairs missing from its plain run's saved scores, so the plain-run files below should be present.
# Needs data/, checkpoints/{rerank_minilm6_per-review_lambda, r2r_minilm6_lambda}, outputs/candidates/{dev,test}.npz
# and, for the reuse, outputs/scores/{minilm6_per-review_lambda_{dev,test}, r2r_minilm6_lambda_{dev_sim,test}}.npz.
# A dropped run resumes from saved parts: rerun.
# Run: nohup bash pool.sh > outputs/log_pool.txt 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"
for f in checkpoints/rerank_minilm6_per-review_lambda checkpoints/r2r_minilm6_lambda \
         outputs/candidates/dev.npz outputs/candidates/test.npz; do
    [ -e "$f" ] || { echo "missing $f"; exit 1; }
done
for f in minilm6_per-review_lambda_dev minilm6_per-review_lambda_test r2r_minilm6_lambda_dev_sim r2r_minilm6_lambda_test; do
    [ -e "outputs/scores/$f.npz" ] || echo "warning: no outputs/scores/$f.npz, that stage scores every pair (slower)"
done

python3 src/pool.py                                       # CPU, ~1 min: outputs/candidates/{dev,test}_pool.npz
python3 src/rerank.py --reranker checkpoints/rerank_minilm6_per-review_lambda --query-form per-review --depth 215 \
    --dev-candidates dev_pool --test-candidates test_pool --test                     # stage 2
python3 src/review_match.py --model checkpoints/r2r_minilm6_lambda --pool --test --test-depth 50   # review-to-review
python3 src/learned_fusion.py --pool --test                                         # CPU (input of stage3_modernbert.sh)
python3 src/learned_fusion.py --pool --context --test                               # + 4 context features (METHODS 21)
python3 src/assign.py --pool --run fusion_logistic+context --test --temperature 0.75   # CPU
echo "done: outputs/assign_fusion_logistic+context_T0.75_pool.csv"
