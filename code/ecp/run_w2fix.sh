#!/bin/bash
# W2 修正版：Qwen2.5 定位（坐标按 smart_resize 尺寸归一化）+ TreeVGR 作答（ECP 压制版）。
# 与原 W2 唯一差别是坐标解析方式，故两者之差只归因于坐标。
#   原 W2 = 73.13（FSP 82.50 / FCP 63.75），用的是 /1000 解析的坐标
# 修正后才能与 W1(73.63) / W3(75.50) 公平比较 —— 后两者用 TreeVGR 坐标，本就按 resize 归一化。
source /root/miniconda3/etc/profile.d/conda.sh
conda activate vlmeval
cd /root/autodl-tmp/ECP
set -a; . /root/autodl-tmp/VLMEvalKit/.env; set +a

O=/root/autodl-tmp/experiments/tree_w
FIX=/root/autodl-tmp/experiments/ecp_fix
LOG=/root/autodl-tmp/logs
TSV=/root/autodl-tmp/LMUData/HRBench4K.tsv
TREE=/root/autodl-tmp/models/TreeVGR-7B
mkdir -p "$O" "$LOG"

LOCK=/tmp/w2fix.lock
if ! mkdir "$LOCK" 2>/dev/null; then echo "ABORT: 已在运行"; exit 1; fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

echo "=== W2fix 开始 $(date '+%F %T') ==="
for r in 0 1; do
  CUDA_VISIBLE_DEVICES=$r python ecp_stage2.py --data "$TSV" --model_path "$TREE" \
    --arch qwen2_5 --stage1 "$FIX/hr4K_s1_fixed.jsonl" \
    --output "$O/W2fix_r${r}.jsonl" --shard $r --nshard 2 \
    > "$LOG/w2fix_r${r}.log" 2>&1 &
done
wait

echo "--- W2fix 判分 $(date '+%F %T') ---"
python ecp_score.py --pred ${O}/W2fix_r?.jsonl --data "$TSV" \
  --out ${O}/W2fix_scored.csv 2>&1 | tail -22
echo "W2FIX_DONE $(date '+%F %T')"
