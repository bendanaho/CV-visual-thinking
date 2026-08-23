#!/bin/bash
# Qwen2.5-VL 单阶段基线 @2240（= ECP 第二阶段的视觉输入总量：全图 960 + 裁剪块 1280）。
# 用途：使表 2 / 表 4 的基线口径与表 1 的 Qwen2-VL 保持一致。
# 已有对照：Qwen2.5 @960 -> HR-4K 59.25 / HR-8K 53.63
source /root/miniconda3/etc/profile.d/conda.sh
conda activate vlmeval
cd /root/autodl-tmp/ECP
set -a; . /root/autodl-tmp/VLMEvalKit/.env; set +a

O=/root/autodl-tmp/experiments/ecp_abl
LOG=/root/autodl-tmp/logs
M=/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct
mkdir -p "$O" "$LOG"

LOCK=/tmp/q25_2240.lock
if ! mkdir "$LOCK" 2>/dev/null; then echo "ABORT: 已在运行"; exit 1; fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

for B in 4K 8K; do
  TSV=/root/autodl-tmp/LMUData/HRBench${B}.tsv
  echo "=== ${B} Qwen2.5 单阶段 tok2240 开始 $(date '+%F %T') ==="
  for r in 0 1; do
    CUDA_VISIBLE_DEVICES=$r python ecp_single.py --data "$TSV" --model_path "$M" --arch qwen2_5 \
      --full_max_tokens 2240 \
      --output "$O/hr${B}_q25tok2240_r${r}.jsonl" --shard $r --nshard 2 \
      > "$LOG/abl_hr${B}_q25tok2240_r${r}.log" 2>&1 &
  done
  wait
  echo "--- ${B} 判分 $(date '+%F %T') ---"
  python ecp_score.py --pred ${O}/hr${B}_q25tok2240_r?.jsonl --data "$TSV" \
    --out ${O}/hr${B}_q25tok2240_scored.csv 2>&1 | tail -20
  echo "=== ${B} 完成 $(date '+%F %T') ==="
done

echo "Q25_2240_DONE $(date '+%F %T')"
