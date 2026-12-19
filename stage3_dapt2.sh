#!/usr/bin/env bash
# METHODS 31: two ways to get more out of the DAPT stage 3 (METHODS 29), each gated on dev before test scoring.
#   A: the DAPT checkpoint scores the fusion's top-50 instead of top-30 (no training).
#   B: one more MLM epoch from the DAPT checkpoint, then the METHODS 20 fine-tune at max-len 2,048 (1,536 cut 5.8% of
#      pairs, and DAPT gained nothing on cut pairs).
# Usage (one step per call; GPU times on an L4):
#   bash stage3_dapt2.sh base     # CPU: the current final fusion on this machine = the reference for the gates
#   bash stage3_dapt2.sh a-dev    # ~30 min: top-50 dev scoring + fusion. Gate: lgbm >= base + 0.005
#   bash stage3_dapt2.sh a-test   # ~5 h: top-50 test scoring (dev parts reused) + fusion with --test
#   bash stage3_dapt2.sh b-dapt   # ~1-1.5 h: MLM epoch 2. Gate: held-out loss below the first DAPT's 1.6164
#   bash stage3_dapt2.sh b-dev    # ~6-7 h: fine-tune + dev scoring + fusion. Gate: lgbm >= base + 0.005
#   bash stage3_dapt2.sh b-test   # ~3-4 h: test scoring + fusion with --test
#   bash stage3_dapt2.sh c-dev    # ~15 min: top-80 dev scoring (top-50 scores reused from A) + fusion. Gate: ens >= A + 0.003
#   bash stage3_dapt2.sh c-test   # ~3 h: the 30 new test pairs per query + fusion with --test
#   bash stage3_dapt2.sh tier A|B|C [MODEL]   # CPU: category-tier prior + assignment -> outputs/2025320061_final.csv
#   bash stage3_dapt2.sh submit A|B|C [MODEL] # CPU: assignment (half the dev-fit T) -> outputs/2025320061_final.csv
#                                     # A|B|C = the stage-3 run named below; MODEL lgbm (default) or ens
# Runs in parts that resume after a dropped runtime (rerank.py scoring, dapt.py every 500 steps); fine-tuning does not.
# If b-dev runs out of memory: TRAIN_BATCH=6 bash stage3_dapt2.sh b-dev
set -euo pipefail
cd "$(dirname "$0")"
MB1=modernbert-dapt_concat_lambda_ep2_top30-of-fusion_logistic   # METHODS 29, the current stage 3
A=${MB1}_top50-of-fusion_logistic
C=${MB1}_top80-of-fusion_logistic
B=modernbert-dapt2_concat_lambda_ep2_top30-of-fusion_logistic
TB=${TRAIN_BATCH:-8}
EXTRA="--extra era_gap --extra mem_bm25 --extra mem_only"       # METHODS 30
COMMON="--query-form concat --rerank-on fusion_logistic --rerank-on-method fusion --rerank-on-w 1.0
        --dev-candidates dev_pool --test-candidates test_pool"
LOG=outputs/log_dapt2.txt
fusion() { python3 src/learned_fusion.py --pool --context --stage3 "$1" $EXTRA "${@:2}" 2>&1 | tee -a $LOG |
           grep -E "^  (logistic|lgbm|ens)"; }
[ -f outputs/scores/era_gap_test_pool.npz ] || python3 src/era_memory.py   # METHODS 30, CPU ~7 min

case "${1:-}" in
  base)   fusion $MB1 ;;
  a-dev)  python3 src/rerank.py --reranker checkpoints/rerank_$MB1 --depth 50 --max-len 1536 $COMMON 2>&1 | tee -a $LOG
          fusion $A ;;
  a-test) python3 src/rerank.py --reranker checkpoints/rerank_$MB1 --depth 50 --max-len 1536 $COMMON --test 2>&1 | tee -a $LOG
          fusion $A --test ;;
  c-dev)  python3 src/rerank.py --reranker checkpoints/rerank_$MB1 --depth 80 --max-len 1536 $COMMON --reuse $A 2>&1 | tee -a $LOG
          fusion $C ;;
  c-test) python3 src/rerank.py --reranker checkpoints/rerank_$MB1 --depth 80 --max-len 1536 $COMMON --reuse $A --test 2>&1 | tee -a $LOG
          fusion $C --test ;;
  tier)   python3 src/tier_prior.py --run "fusion_${3:-lgbm}+context+${!2}+era_gap+mem_bm25+mem_only" --out outputs/2025320061_final.csv ;;
  b-dapt) python3 src/dapt.py --init checkpoints/dapt_modernbert-base --suffix _ep2 --lr 5e-5 --smoke
          python3 src/dapt.py --init checkpoints/dapt_modernbert-base --suffix _ep2 --lr 5e-5 2>&1 | tee -a $LOG ;;
  b-dev)  python3 src/rerank.py --reranker modernbert-dapt2 --train --loss lambda --query-form concat --negatives 7 \
              --max-len 2048 --train-batch $TB --smoke     # minutes: memory and plumbing before the long run
          rm -rf checkpoints/rerank_modernbert-dapt2_concat_lambda_smoke
          python3 src/rerank.py --reranker modernbert-dapt2 --train --loss lambda --depth 30 --negatives 7 --max-len 2048 \
              --train-batch $TB --epochs 2 --lr 3e-5 $COMMON 2>&1 | tee -a $LOG
          fusion $A --stage3 $B ;;   # B as a second stage-3 feature next to A (gate: lgbm >= A + 0.005)
  b-test) python3 src/rerank.py --reranker checkpoints/rerank_$B --depth 30 --max-len 2048 $COMMON --test 2>&1 | tee -a $LOG
          fusion $A --stage3 $B --test ;;
  submit) RUN="fusion_${3:-lgbm}+context+${!2}+era_gap+mem_bm25+mem_only"
          FIT=$(python3 src/assign.py --pool --run "$RUN" --temperature auto --test | awk '/test temperature/ {print $3}')
          T=$(python3 -c "print(round($FIT * 0.5, 3))")
          python3 src/assign.py --pool --run "$RUN" --test --temperature $T
          cp "outputs/assign_${RUN}_T${T}_pool.csv" outputs/2025320061_final.csv
          echo "T $T -> outputs/2025320061_final.csv" ;;
  *)      sed -n 2,20p "$0"; exit 1 ;;
esac
