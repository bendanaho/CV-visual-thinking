#!/bin/bash
# ECP 全量：HR-4K 与 HR-8K，各自两阶段，双卡按行号奇偶分片并行。
# 口径 = 官方代码默认（ratio=0.25 / full 960 tokens / crop 1280 tokens）。
source /root/miniconda3/etc/profile.d/conda.sh
conda activate vlmeval
cd /root/autodl-tmp/ECP
set -a; . /root/autodl-tmp/VLMEvalKit/.env; set +a

OUT=/root/autodl-tmp/experiments/ecp
LOG=/root/autodl-tmp/logs
mkdir -p "$OUT" "$LOG"

run_stage () {           # $1=脚本 $2=TSV $3=输出前缀 $4...=额外参数
  local script=$1 tsv=$2 pref=$3; shift 3
  for r in 0 1; do
    CUDA_VISIBLE_DEVICES=$r python "$script" --data "$tsv" \
      --output "${pref}_r${r}.jsonl" --shard $r --nshard 2 "$@" \
      > "$LOG/$(basename ${pref})_$(basename $script .py)_r${r}.log" 2>&1 &
  done
  wait
}

for BENCH in 4K 8K; do
  TSV=/root/autodl-tmp/LMUData/HRBench${BENCH}.tsv
  echo "=== [$BENCH] stage1 $(date '+%F %T') ==="
  run_stage ecp_stage1.py "$TSV" "$OUT/hr${BENCH}_s1"
  wc -l ${OUT}/hr${BENCH}_s1_r*.jsonl

  echo "=== [$BENCH] stage2 $(date '+%F %T') ==="
  cat ${OUT}/hr${BENCH}_s1_r0.jsonl ${OUT}/hr${BENCH}_s1_r1.jsonl > ${OUT}/hr${BENCH}_s1.jsonl
  run_stage ecp_stage2.py "$TSV" "$OUT/hr${BENCH}_s2" --stage1 ${OUT}/hr${BENCH}_s1.jsonl
  wc -l ${OUT}/hr${BENCH}_s2_r*.jsonl

  echo "=== [$BENCH] 判分 $(date '+%F %T') ==="
  python ecp_score.py --pred ${OUT}/hr${BENCH}_s2_r0.jsonl ${OUT}/hr${BENCH}_s2_r1.jsonl \
    --data "$TSV" --out ${OUT}/hr${BENCH}_scored.csv 2>&1 | tail -30
done

echo "ECP_ALL_DONE $(date '+%F %T')"
