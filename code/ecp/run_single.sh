#!/bin/bash
# ECP 单阶段对照：同提示词、同 960 token 预算，不做定位与裁剪。
source /root/miniconda3/etc/profile.d/conda.sh
conda activate vlmeval
cd /root/autodl-tmp/ECP
set -a; . /root/autodl-tmp/VLMEvalKit/.env; set +a

OUT=/root/autodl-tmp/experiments/ecp
LOG=/root/autodl-tmp/logs
mkdir -p "$OUT" "$LOG"

for BENCH in 4K 8K; do
  TSV=/root/autodl-tmp/LMUData/HRBench${BENCH}.tsv
  echo "=== [$BENCH] single-stage $(date '+%F %T') ==="
  for r in 0 1; do
    CUDA_VISIBLE_DEVICES=$r python ecp_single.py --data "$TSV" \
      --output "$OUT/hr${BENCH}_single_r${r}.jsonl" --shard $r --nshard 2 \
      > "$LOG/hr${BENCH}_single_r${r}.log" 2>&1 &
  done
  wait
  wc -l ${OUT}/hr${BENCH}_single_r*.jsonl

  echo "=== [$BENCH] 判分 $(date '+%F %T') ==="
  python ecp_score.py --pred ${OUT}/hr${BENCH}_single_r0.jsonl ${OUT}/hr${BENCH}_single_r1.jsonl \
    --data "$TSV" --out ${OUT}/hr${BENCH}_single_scored.csv 2>&1 | tail -25
done

echo "SINGLE_ALL_DONE $(date '+%F %T')"
