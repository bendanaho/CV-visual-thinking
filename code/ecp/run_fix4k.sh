#!/bin/bash
# 因果检验：8K 的 stage1 坐标按 smart_resize 尺寸重新归一化后，只重跑 stage2。
# 其余一切（模型、提示词、裁剪比例、分辨率预算、判分口径）与原 ECP 运行完全一致，
# 故两次结果之差只能归因于坐标解析方式。
#   原结果 Overall 67.25（FSP 77.50 / FCP 57.00）
#   4K 图主体为方形，/1000 相当于各向同性压缩 16%%，检验其代价有多大。
source /root/miniconda3/etc/profile.d/conda.sh
conda activate vlmeval
cd /root/autodl-tmp/ECP
set -a; . /root/autodl-tmp/VLMEvalKit/.env; set +a

O=/root/autodl-tmp/experiments/ecp_fix
LOG=/root/autodl-tmp/logs
TSV=/root/autodl-tmp/LMUData/HRBench4K.tsv
M=/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct
mkdir -p "$O" "$LOG"

LOCK=/tmp/fix4k.lock
if ! mkdir "$LOCK" 2>/dev/null; then echo "ABORT: 已在运行"; exit 1; fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

echo "=== FIX4K 开始 $(date '+%F %T') ==="
for r in 0 1; do
  CUDA_VISIBLE_DEVICES=$r python ecp_stage2.py --data "$TSV" --model_path "$M" \
    --arch qwen2_5 --stage1 "$O/hr4K_s1_fixed.jsonl" \
    --output "$O/hr4K_s2fix_r${r}.jsonl" --shard $r --nshard 2 \
    > "$LOG/fix4k_r${r}.log" 2>&1 &
done
wait

echo "--- 判分 $(date '+%F %T') ---"
python ecp_score.py --pred ${O}/hr4K_s2fix_r?.jsonl --data "$TSV" \
  --out ${O}/hr4K_fix_scored.csv 2>&1 | tail -22
echo "FIX4K_DONE $(date '+%F %T')"
