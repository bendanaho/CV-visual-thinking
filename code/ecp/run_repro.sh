#!/bin/bash
# 任务2 复现：严格照 ECP 官方设置跑 Qwen2-VL-7B，对齐论文 Table 2。
#   对齐目标（主）：ECP 两阶段  HR-4K 68.3 / HR-8K 60.3
#   对齐目标（次）：单阶段      HR-4K 62.5 / HR-8K 55.1
# 官方语义开关：--arch qwen2、--strict_official（stage1 只接受两个数，bbox 判失败）
source /root/miniconda3/etc/profile.d/conda.sh
conda activate vlmeval
cd /root/autodl-tmp/ECP
set -a; . /root/autodl-tmp/VLMEvalKit/.env; set +a

M=/root/autodl-tmp/models/Qwen2-VL-7B-Instruct
OUT=/root/autodl-tmp/experiments/ecp_repro
LOG=/root/autodl-tmp/logs
mkdir -p "$OUT" "$LOG"

par () {                 # $1=脚本 $2=TSV $3=输出前缀 $4...=额外参数
  local script=$1 tsv=$2 pref=$3; shift 3
  for r in 0 1; do
    CUDA_VISIBLE_DEVICES=$r python "$script" --data "$tsv" --model_path "$M" --arch qwen2 \
      --output "${pref}_r${r}.jsonl" --shard $r --nshard 2 "$@" \
      > "$LOG/repro_$(basename ${pref})_$(basename $script .py)_r${r}.log" 2>&1 &
  done
  wait
}

for B in 4K 8K; do
  TSV=/root/autodl-tmp/LMUData/HRBench${B}.tsv

  echo "=== [$B] 单阶段 $(date '+%F %T') ==="
  par ecp_single.py "$TSV" "$OUT/hr${B}_single"
  python ecp_score.py --pred ${OUT}/hr${B}_single_r?.jsonl --data "$TSV" \
    --out ${OUT}/hr${B}_single_scored.csv 2>&1 | tail -22

  echo "=== [$B] ECP stage1 $(date '+%F %T') ==="
  par ecp_stage1.py "$TSV" "$OUT/hr${B}_s1" --strict_official
  cat ${OUT}/hr${B}_s1_r0.jsonl ${OUT}/hr${B}_s1_r1.jsonl > ${OUT}/hr${B}_s1.jsonl

  echo "=== [$B] ECP stage2 $(date '+%F %T') ==="
  par ecp_stage2.py "$TSV" "$OUT/hr${B}_s2" --stage1 ${OUT}/hr${B}_s1.jsonl
  python ecp_score.py --pred ${OUT}/hr${B}_s2_r?.jsonl --data "$TSV" \
    --out ${OUT}/hr${B}_ecp_scored.csv 2>&1 | tail -22
done

echo "REPRO_ALL_DONE $(date '+%F %T')"
